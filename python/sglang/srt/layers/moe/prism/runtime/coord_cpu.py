"""Choose the CPU for the kt flag-sync coordinator thread (kt cpu_backend/flag_sync.h).

The coordinator busy-polls a doorbell word while the server decodes. Placed badly it time-shares a CPU
with a kt worker, the server's own threads or another process, and every graph decode step waits for it.
With SGLANG_PRISM_FLAG_SYNC_CPU unset or "auto" the runtime picks a CPU at start-up, after kt has
started its worker pool; an explicit number is used as given (with a warning if it breaks a rule below).

Rules (`choose_coord_cpu`, a pure function so it can be tested on any topology):

  never      a CPU a kt worker is bound to, a CPU in the server process's affinity mask, or a CPU
             outside the online/cgroup-allowed set;
  tier 1     a core none of whose SMT threads is a kt worker or server CPU;
  tier 2     the SMT sibling of a kt worker (only when no tier-1 core is left);
  tier 3     the SMT sibling of a server CPU (last resort, logged as a warning).

Within the candidates, in order: a CPU that is idle right now (another process using it would
time-share with the spinning coordinator, which is worse than sharing a core through SMT), the lower
tier, a CPU on the preferred NUMA node (the GPU's, else the kt workers'), the core whose threads are
the most idle, the lowest CPU number. If nothing is left the coordinator stays unpinned and a warning
says what to set. The server mask counts only when the process is actually pinned (a mask that covers
every allowed CPU means "not pinned" and excludes nothing).

kt worker CPUs are read from the threads themselves: kt names its pool threads "numa_<node>_t_<i>"
(and "numa_<node>_m_<i>" for the per-node main thread) and binds each to one CPU with hwloc
(worker_pool.cpp), so /proc/self/task/<tid>/comm + Cpus_allowed_list give the binding without a kt API.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

#: below this idle fraction (sampled from /proc/stat) a CPU counts as busy
BUSY_IDLE_FRAC = 0.5
#: length of the /proc/stat sample taken at start-up
IDLE_SAMPLE_S = 0.25
#: kt worker pool thread names (worker_pool.cpp: InNumaPool workers and NumaJobDistributor mains)
KT_WORKER_COMM = re.compile(r"^numa_\d+_[tm]_\d+$")
#: name the coordinator gives itself (flag_sync.h loop_)
COORD_COMM = "kt_flag_coord"

ENV = "SGLANG_PRISM_FLAG_SYNC_CPU"


@dataclass(frozen=True)
class Topology:
    allowed: frozenset          # online CPUs this process may use (cgroup cpuset applied)
    siblings: Mapping           # cpu -> frozenset of the CPUs of its core (itself included)
    numa: Mapping               # cpu -> NUMA node

    def core(self, cpu: int) -> frozenset:
        return self.siblings.get(cpu, frozenset((cpu,)))


@dataclass(frozen=True)
class CoordChoice:
    cpu: int                    # -1 = leave unpinned
    reason: str
    warnings: tuple = field(default_factory=tuple)


def parse_cpu_list(text: str) -> set:
    """ "0-3,8,10-11" -> {0,1,2,3,8,10,11} (sysfs / procfs cpu list format)."""
    out = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def fmt_cpus(cpus: Iterable[int]) -> str:
    """{0,1,2,5} -> "0-2,5"."""
    cs = sorted(cpus)
    if not cs:
        return "none"
    runs, start, prev = [], cs[0], cs[0]
    for c in cs[1:]:
        if c != prev + 1:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


# ── pure selection ────────────────────────────────────────────────────────

def _tier(cpu: int, topo: Topology, server: frozenset, kt: frozenset) -> int:
    core = topo.core(cpu)
    if core & server:
        return 3
    if core & kt:
        return 2
    return 1


def _effective_server(topo: Topology, server_cpus: Iterable[int]) -> frozenset:
    s = frozenset(server_cpus) & topo.allowed
    return frozenset() if s >= topo.allowed else s     # mask covering everything = not pinned


def choose_coord_cpu(topo: Topology, server_cpus: Iterable[int], kt_cpus: Iterable[int],
                     idle: Optional[Mapping] = None,
                     prefer_nodes: Optional[Iterable[int]] = None) -> CoordChoice:
    """Pick the coordinator CPU. idle: cpu -> idle fraction in [0, 1] (None = unknown, all idle).
    prefer_nodes: NUMA nodes to prefer (None = no preference)."""
    server = _effective_server(topo, server_cpus)
    kt = frozenset(kt_cpus)
    idle = idle or {}
    pref = frozenset(prefer_nodes) if prefer_nodes is not None else None
    cands = sorted(topo.allowed - kt - server)
    if not cands:
        return CoordChoice(
            -1, f"no CPU left: allowed {fmt_cpus(topo.allowed)}, kt workers {fmt_cpus(kt)}, "
                f"server {fmt_cpus(server)}",
            (f"flag-sync coordinator left unpinned: every allowed CPU is a kt worker or server CPU. "
             f"Lower SGLANG_PRISM_CPUINFER_THREADS by one to free a core, or set {ENV}=<cpu> to "
             f"share one on purpose.",))

    def own_idle(c):
        return float(idle.get(c, 1.0))

    def core_idle(c):
        return min(float(idle.get(s, 1.0)) for s in topo.core(c))

    def key(c):
        return (own_idle(c) < BUSY_IDLE_FRAC,
                _tier(c, topo, server, kt),
                pref is not None and topo.numa.get(c, 0) not in pref,
                -round(core_idle(c), 2),
                c)

    best = min(cands, key=key)
    tier = _tier(best, topo, server, kt)
    node = topo.numa.get(best, 0)
    why = {1: "free core (no kt worker or server CPU on it)",
           2: "SMT sibling of a kt worker (no fully free core left)",
           3: "SMT sibling of a server CPU (last resort)"}[tier]
    parts = [why, f"NUMA node {node}"
             + ("" if pref is None else (" (preferred)" if node in pref else
                                         f" (preferred {fmt_cpus(pref)} had no better candidate)"))]
    if idle:
        parts.append(f"idle {own_idle(best):.0%}, core idle {core_idle(best):.0%}")
    parts.append(f"kt workers {fmt_cpus(kt)}, server {fmt_cpus(server) if server else 'not pinned'}")
    warns = []
    if tier == 3:
        warns.append(f"flag-sync coordinator on CPU {best} shares a core with the server's CPUs "
                     f"{fmt_cpus(topo.core(best) & server)}: no other CPU was free.")
    if own_idle(best) < BUSY_IDLE_FRAC:
        warns.append(f"flag-sync coordinator CPU {best} is busy right now (idle {own_idle(best):.0%}): "
                     f"every candidate CPU is in use by another process.")
    return CoordChoice(best, "; ".join(parts), tuple(warns))


def check_coord_cpu(cpu: int, topo: Topology, server_cpus: Iterable[int], kt_cpus: Iterable[int],
                    idle: Optional[Mapping] = None) -> list:
    """Rules an explicitly given coordinator CPU breaks (empty = none)."""
    server = _effective_server(topo, server_cpus)
    kt = frozenset(kt_cpus)
    idle = idle or {}
    out = []
    if cpu not in topo.allowed:
        out.append(f"CPU {cpu} is not online or not allowed for this process "
                   f"(allowed {fmt_cpus(topo.allowed)}): pinning will fail")
    if cpu in kt:
        out.append(f"CPU {cpu} is a kt worker CPU: the coordinator time-shares it with that worker")
    if cpu in server:
        out.append(f"CPU {cpu} is in the server's affinity mask {fmt_cpus(server)}")
    elif topo.core(cpu) & server:
        out.append(f"CPU {cpu} is the SMT sibling of server CPU(s) {fmt_cpus(topo.core(cpu) & server)}")
    if cpu not in kt and topo.core(cpu) & kt:
        free = [c for c in topo.allowed - kt - server if _tier(c, topo, server, kt) == 1]
        if free:
            out.append(f"CPU {cpu} is the SMT sibling of kt worker CPU(s) {fmt_cpus(topo.core(cpu) & kt)} "
                       f"while fully free cores exist (e.g. CPU {min(free)})")
    if cpu in idle and idle[cpu] < BUSY_IDLE_FRAC:
        out.append(f"CPU {cpu} is busy right now (idle {idle[cpu]:.0%})")
    return out


# ── probes (Linux /proc and /sys) ─────────────────────────────────────────

def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _cgroup_cpus(proc: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> Optional[set]:
    """cgroup v2 cpuset.cpus.effective of this process (None = unknown / v1)."""
    text = _read(proc)
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("0::"):
            t = _read(os.path.join(root, line[3:].lstrip("/"), "cpuset.cpus.effective"))
            if t and t.strip():
                return parse_cpu_list(t)
    return None


def read_topology(sysfs: str = "/sys/devices/system/cpu",
                  nodes: str = "/sys/devices/system/node") -> Topology:
    t = _read(os.path.join(sysfs, "online"))
    online = parse_cpu_list(t) if t else set(range(os.cpu_count() or 1))
    cg = _cgroup_cpus()
    allowed = online & cg if cg else online
    siblings = {}
    for c in online:
        s = _read(os.path.join(sysfs, f"cpu{c}", "topology", "thread_siblings_list"))
        siblings[c] = frozenset(parse_cpu_list(s)) if s else frozenset((c,))
    numa = {}
    try:
        for d in os.listdir(nodes):
            m = re.fullmatch(r"node(\d+)", d)
            t = m and _read(os.path.join(nodes, d, "cpulist"))
            if t:
                for c in parse_cpu_list(t):
                    numa[c] = int(m.group(1))
    except OSError:
        pass
    return Topology(frozenset(allowed), siblings, numa)


def _thread_affinity(task_dir: str, tid: str) -> tuple:
    comm = (_read(os.path.join(task_dir, tid, "comm")) or "").strip()
    cpus = None
    for line in (_read(os.path.join(task_dir, tid, "status")) or "").splitlines():
        if line.startswith("Cpus_allowed_list:"):
            cpus = parse_cpu_list(line.split(":", 1)[1])
    return comm, cpus


def kt_worker_cpus(task_dir: str = "/proc/self/task") -> tuple:
    """(CPUs kt pool threads are bound to, names of kt pool threads found unbound)."""
    bound, unbound = set(), []
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return bound, unbound
    for tid in tids:
        comm, cpus = _thread_affinity(task_dir, tid)
        if not KT_WORKER_COMM.match(comm) or cpus is None:
            continue
        if len(cpus) == 1:
            bound |= cpus
        else:
            unbound.append(comm)
    return bound, unbound


def thread_cpus(name: str, task_dir: str = "/proc/self/task") -> Optional[set]:
    """Affinity of the first thread of this process named `name` (None = no such thread)."""
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return None
    for tid in tids:
        comm, cpus = _thread_affinity(task_dir, tid)
        if comm == name:
            return cpus
    return None


def _proc_stat(path: str) -> dict:
    out = {}
    for line in (_read(path) or "").splitlines():
        m = re.match(r"cpu(\d+)\s+(.*)", line)
        if m:
            v = [int(x) for x in m.group(2).split()]
            idle = v[3] + (v[4] if len(v) > 4 else 0)             # idle + iowait
            out[int(m.group(1))] = (idle, sum(v[:8]))              # guest is already in user
    return out


def sample_idle(interval_s: float = IDLE_SAMPLE_S, path: str = "/proc/stat") -> dict:
    """cpu -> idle fraction over `interval_s` ({} if /proc/stat is unreadable)."""
    a = _proc_stat(path)
    if not a:
        return {}
    time.sleep(interval_s)
    b = _proc_stat(path)
    out = {}
    for c, (i1, t1) in b.items():
        if c in a:
            di, dt = i1 - a[c][0], t1 - a[c][1]
            out[c] = max(0.0, min(1.0, di / dt)) if dt > 0 else 1.0
    return out


def gpu_numa_node(device) -> Optional[int]:
    """NUMA node of a CUDA device's PCI slot (None = unknown)."""
    try:
        import torch

        p = torch.cuda.get_device_properties(device)
        bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        t = _read(f"/sys/bus/pci/devices/{bus}/numa_node")
        n = int(t) if t else -1
        return n if n >= 0 else None
    except Exception:
        return None


# ── start-up entry point ──────────────────────────────────────────────────

def resolve_coord_cpu(configured: Optional[int], *, cpuinfer_threads: int, device=None,
                      log: logging.Logger = logger) -> int:
    """CPU to pass to flag_sync_start. configured: None = auto, -1 = unpinned, N = CPU N.
    Call after kt has started its worker pool. Never raises: a probe failure leaves it unpinned."""
    if configured is not None and configured < 0:
        log.info("[prism] flag-sync coordinator unpinned (%s=%d)", ENV, configured)
        return -1
    try:
        topo = read_topology()
        server = os.sched_getaffinity(os.getpid())
        kt, unbound = kt_worker_cpus()
        if unbound:
            log.warning("[prism] kt pool threads without a single-CPU binding: %s", ", ".join(sorted(unbound)))
        if not kt:
            # kt did not bind (or renamed) its pool threads: fall back to its documented layout
            kt = set(range(cpuinfer_threads)) & topo.allowed
            log.warning("[prism] no bound kt worker threads found; assuming kt workers on CPUs %s",
                        fmt_cpus(kt))
        idle = sample_idle()
        if configured is not None:
            for v in check_coord_cpu(configured, topo, server, kt, idle):
                log.warning("[prism] %s=%d: %s", ENV, configured, v)
            return configured
        gnode = gpu_numa_node(device) if device is not None else None
        pref = {gnode} if gnode is not None else ({topo.numa.get(c, 0) for c in kt} or None)
        choice = choose_coord_cpu(topo, server, kt, idle, pref)
        for w in choice.warnings:
            log.warning("[prism] %s", w)
        src = "GPU" if gnode is not None else "kt workers"
        log.info("[prism] flag-sync coordinator CPU %d chosen automatically (preferred NUMA node(s) from %s): %s",
                 choice.cpu, src, choice.reason)
        return choice.cpu
    except Exception as e:  # selection is best-effort: never fail start-up over it
        log.warning("[prism] flag-sync coordinator CPU selection failed (%r); leaving it unpinned. "
                    "Set %s=<cpu> to pin it.", e, ENV)
        return -1 if configured is None else configured


def verify_coord_pinned(cpu: int, *, timeout_s: float = 1.0, log: logging.Logger = logger) -> Optional[bool]:
    """After flag_sync_start: did the coordinator thread get pinned to `cpu`? kt only logs a failed
    sched_setaffinity to stderr (e.g. a cpuset cgroup forbids the CPU); then the thread keeps the
    affinity of the thread that started it. None = could not tell (no such thread found)."""
    if cpu < 0:
        return None
    deadline = time.monotonic() + timeout_s
    cpus = None
    while time.monotonic() < deadline:
        cpus = thread_cpus(COORD_COMM)
        if cpus == {cpu}:
            return True
        if cpus is not None:      # the thread names itself after its sched_setaffinity: final
            break
        time.sleep(0.01)
    if cpus is None:
        log.warning("[prism] could not find the flag-sync coordinator thread (%s) to verify its pinning",
                    COORD_COMM)
        return None
    log.warning("[prism] flag-sync coordinator was not pinned to CPU %d (sched_setaffinity failed, see "
                "stderr); it runs on CPUs %s instead. Set %s to an allowed CPU or -1.",
                cpu, fmt_cpus(cpus), ENV)
    return False
