"""CPU-only contracts for flag-sync: error surfacing (executor check, fatal monitor) and the automatic
coordinator CPU choice. No CUDA, no kt build needed (kt is faked)."""
import ctypes
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from sglang.srt.layers.moe.prism.executor import PrismExecutor
from sglang.srt.layers.moe.prism.runtime import coord_cpu as cc
from sglang.srt.layers.moe.prism.runtime.flag_monitor import FlagSyncMonitor, classify


# ── Fix 1: executor check at the first MoE layer of each eager forward ─────

class _Reached(Exception):
    """run_layer got past the flag check into the forward proper."""


@pytest.fixture(autouse=True)
def _no_cuda_capture_query(monkeypatch):
    # the real query needs a CUDA context; these tests run without a GPU
    import torch

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


class FakeCold:
    def __init__(self, error=None):
        self.error, self.checks = error, 0

    def flag_check(self):
        self.checks += 1
        if self.error:
            raise RuntimeError(f"prism flag-sync: the kt coordinator reported an error: {self.error}")


def make_executor(cold, *, flag_sync=True, capture=False, layers=(3, 5, 7)):
    ex = PrismExecutor.__new__(PrismExecutor)
    ex._flag_sync = flag_sync
    ex._cold = cold
    ex._tiers = {l: object() for l in layers}
    ex._force_graph_path = False
    ex._capture_mode_fn = lambda: capture
    ex._plan = SimpleNamespace(dims=SimpleNamespace(intermediate_size=8, hidden_size=8))

    def plan_flow(*a, **k):
        raise _Reached
    ex._plan_flow = plan_flow
    return ex


def run_layer(ex, layer):
    import torch

    x = torch.zeros(4, 8)
    ids = torch.zeros(4, 2, dtype=torch.int64)
    return ex.run_layer(layer, x, ids, torch.ones(4, 2))


def test_coordinator_error_fails_next_prefill():
    cold = FakeCold(error="watchdog: site 3 running > timeout; done written to unblock the GPU")
    ex = make_executor(cold)
    with pytest.raises(RuntimeError, match="flag-sync.*watchdog: site 3"):
        run_layer(ex, 3)
    assert cold.checks == 1


def test_no_error_no_change():
    cold = FakeCold()
    ex = make_executor(cold)
    with pytest.raises(_Reached):
        run_layer(ex, 3)                     # checked, then the forward proceeds
    assert cold.checks == 1
    with pytest.raises(_Reached):
        run_layer(ex, 5)                     # only the first MoE layer checks
    assert cold.checks == 1


def test_no_check_in_graph_path_or_when_off():
    cold = FakeCold(error="boom")
    with pytest.raises(_Reached):
        run_layer(make_executor(cold, capture=True), 3)     # capture / capture warm-up: no host call
    with pytest.raises(_Reached):
        run_layer(make_executor(cold, flag_sync=False), 3)  # flag-sync off: unchanged
    assert cold.checks == 0


def test_cold_backend_flag_check_message():
    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend

    kt = KtColdBackend.__new__(KtColdBackend)
    errs = ["site 2: bad alloc", ""]
    kt.cpuinfer = SimpleNamespace(flag_take_error=lambda: errs.pop(0), flag_stats=lambda: (10, 1, 4))
    with pytest.raises(RuntimeError, match=r"prism flag-sync.*\(1 error\(s\) so far\): site 2: bad alloc"):
        kt.flag_check()
    kt.flag_check()                          # error taken: next check passes


# ── Fix 3: any coordinator error is fatal (monitor thread) ─────────────────

class FakeCpuInfer:
    def __init__(self):
        self.errors, self.msg = 0, ""

    def fail(self, msg):
        self.errors += 1
        self.msg = self.msg or msg

    def flag_stats(self):
        return (100, self.errors, 4)

    def flag_take_error(self):
        m, self.msg = self.msg, ""
        return m


def test_monitor_watchdog_release_triggers_shutdown():
    ci, fired = FakeCpuInfer(), []
    mon = FlagSyncMonitor(ci, poll_s=0.01, on_fatal=fired.append).start()
    time.sleep(0.05)
    assert not fired                         # normal operation: nothing
    ci.fail("watchdog: doorbell 7 unanswered > timeout; done written to unblock the GPU")
    t0 = time.monotonic()
    while not fired and time.monotonic() - t0 < 2:
        time.sleep(0.01)
    mon.stop()
    assert len(fired) == 1
    assert "FATAL (watchdog release" in fired[0] and "doorbell 7" in fired[0]


def test_monitor_task_error_is_fatal_and_baseline_respected():
    ci, fired = FakeCpuInfer(), []
    ci.errors = 2                            # errors from before the monitor started do not count
    mon = FlagSyncMonitor(ci, on_fatal=fired.append)
    assert not mon.poll_once() and not fired
    ci.fail("site 4: std::bad_alloc")
    assert mon.poll_once()
    assert "FATAL (kt task error" in fired[0] and "site 4" in fired[0]
    assert classify("watchdog: site 1 running > timeout") == "watchdog release"


def test_monitor_poll_failure_does_not_fire():
    class Broken(FakeCpuInfer):
        calls = 0

        def flag_stats(self):
            Broken.calls += 1
            if Broken.calls > 1:
                raise RuntimeError("transient")
            return (0, 0, 0)
    fired = []
    mon = FlagSyncMonitor(Broken(), poll_s=0.01, on_fatal=fired.append).start()
    time.sleep(0.05)
    mon.stop()
    assert not fired


# ── Fix 2: coordinator CPU choice ──────────────────────────────────────────

def smt_topology(cores, nodes=1, smt=True):
    """Linux numbering: CPU i and i+cores are siblings; cores split evenly over nodes."""
    per = cores // nodes
    sib, numa = {}, {}
    for c in range(cores):
        pair = frozenset((c, c + cores)) if smt else frozenset((c,))
        for t in pair:
            sib[t] = pair
            numa[t] = c // per
    return cc.Topology(frozenset(sib), sib, numa)


ONE_NODE_48 = smt_topology(48)                            # 48 cores, SMT, 1 node
SERVER_4 = {46, 47, 94, 95}
TWO_NODE_16 = smt_topology(16, nodes=2)                   # 2 sockets x 8 cores, SMT, 2 nodes


def test_48core_45_kt_threads_picks_free_core():
    ch = cc.choose_coord_cpu(ONE_NODE_48, SERVER_4, set(range(45)), prefer_nodes={0})
    assert ch.cpu == 45 and not ch.warnings
    assert "free core" in ch.reason


def test_48core_46_kt_threads_falls_to_kt_sibling():
    ch = cc.choose_coord_cpu(ONE_NODE_48, SERVER_4, set(range(46)), prefer_nodes={0})
    assert ch.cpu == 48 and "SMT sibling of a kt worker" in ch.reason
    assert ch.cpu not in SERVER_4 and ch.cpu - 48 in range(46)


def test_busy_cpu_is_avoided():
    idle = {c: 1.0 for c in ONE_NODE_48.allowed}
    idle[45] = 0.1                                        # another process on CPU 45
    ch = cc.choose_coord_cpu(ONE_NODE_48, SERVER_4, set(range(45)), idle)
    assert ch.cpu == 93                                   # the other thread of the free core
    idle[93] = 0.0
    ch = cc.choose_coord_cpu(ONE_NODE_48, SERVER_4, set(range(45)), idle)
    assert ch.cpu == 48                                   # idle kt sibling beats a busy free core


def test_two_socket_prefers_gpu_node():
    kt = set(range(0, 7)) | set(range(8, 15))             # 7 workers per node
    ch = cc.choose_coord_cpu(TWO_NODE_16, set(), kt, prefer_nodes={0})
    assert ch.cpu == 7 and "NUMA node 0 (preferred)" in ch.reason
    ch = cc.choose_coord_cpu(TWO_NODE_16, set(), kt, prefer_nodes={1})
    assert ch.cpu == 15
    ch = cc.choose_coord_cpu(TWO_NODE_16, set(range(32)), kt)     # mask covering everything = not pinned
    assert ch.cpu == 7 and "not pinned" in ch.reason


def test_two_socket_pinned_server_and_full_kt():
    kt = set(range(0, 8)) | set(range(8, 15))
    ch = cc.choose_coord_cpu(TWO_NODE_16, {15, 31}, kt, prefer_nodes={0})
    assert ch.cpu == 16                                   # no free core: a kt sibling, GPU node first
    assert cc.choose_coord_cpu(TWO_NODE_16, {15, 31}, kt, prefer_nodes={1}).cpu == 24


def test_smt_off():
    t = smt_topology(8, smt=False)
    ch = cc.choose_coord_cpu(t, {7}, set(range(6)))
    assert ch.cpu == 6 and "free core" in ch.reason
    ch = cc.choose_coord_cpu(t, {7}, set(range(7)))
    assert ch.cpu == -1 and ch.warnings and "SGLANG_PRISM_CPUINFER_THREADS" in ch.warnings[0]


def test_kt_on_every_core_no_crash():
    ch = cc.choose_coord_cpu(ONE_NODE_48, SERVER_4, set(range(96)))
    assert ch.cpu == -1 and "unpinned" in ch.warnings[0]


def test_server_sibling_is_last_resort():
    t = smt_topology(4)                                   # CPUs 0-7, i / i+4 siblings
    ch = cc.choose_coord_cpu(t, {3}, {0, 1, 2, 4, 5, 6})
    assert ch.cpu == 7 and ch.warnings and "shares a core with the server" in ch.warnings[0]


def test_explicit_cpu_checks():
    kt = set(range(45))
    assert cc.check_coord_cpu(45, ONE_NODE_48, SERVER_4, kt) == []
    assert any("kt worker CPU" in v for v in cc.check_coord_cpu(3, ONE_NODE_48, SERVER_4, kt))
    assert any("affinity mask" in v for v in cc.check_coord_cpu(46, ONE_NODE_48, SERVER_4, kt))
    assert any("sibling of server" in v
               for v in cc.check_coord_cpu(46, ONE_NODE_48, {47, 94, 95}, kt))
    assert any("fully free cores exist (e.g. CPU 45)" in v
               for v in cc.check_coord_cpu(50, ONE_NODE_48, SERVER_4, kt))
    assert any("not online" in v for v in cc.check_coord_cpu(200, ONE_NODE_48, SERVER_4, kt))
    assert any("busy" in v for v in cc.check_coord_cpu(45, ONE_NODE_48, SERVER_4, kt, {45: 0.2}))


def test_cpu_list_round_trip():
    assert cc.parse_cpu_list("0-3,8, 10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert cc.fmt_cpus({0, 1, 2, 5, 7, 8}) == "0-2,5,7-8"


def test_proc_stat_sampling(tmp_path, monkeypatch):
    stat = tmp_path / "stat"
    rows = iter([
        "cpu  1 1 1 1\ncpu0 100 0 0 900 0 0 0 0 0 0\ncpu1 100 0 0 900 0 0 0 0 0 0\n",
        "cpu  1 1 1 1\ncpu0 190 0 0 910 0 0 0 0 0 0\ncpu1 110 0 0 990 0 0 0 0 0 0\n",
    ])

    def read(path):
        return next(rows) if path == str(stat) else None
    monkeypatch.setattr(cc, "_read", read)
    idle = cc.sample_idle(0.0, str(stat))
    assert idle[0] == pytest.approx(0.1) and idle[1] == pytest.approx(0.9)


def test_kt_worker_cpus_from_task_dir(tmp_path):
    def task(tid, comm, cpus):
        d = tmp_path / str(tid)
        d.mkdir()
        (d / "comm").write_text(comm + "\n")
        (d / "status").write_text(f"Name:\t{comm}\nCpus_allowed_list:\t{cpus}\n")
    task(1, "python", "46-47,94-95")
    task(2, "numa_0_m_0", "0")
    task(3, "numa_0_t_1", "1")
    task(4, "numa_1_t_9", "17")
    task(5, "numa_0_t_2", "0-95")                      # binding failed
    task(6, "kt_flag_coord", "45")
    bound, unbound = cc.kt_worker_cpus(str(tmp_path))
    assert bound == {0, 1, 17} and unbound == ["numa_0_t_2"]
    assert cc.thread_cpus("kt_flag_coord", str(tmp_path)) == {45}


linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc needed")


@linux
def test_kt_worker_cpus_live_thread():
    """A real thread named like a kt worker and bound to one CPU is found through /proc/self/task."""
    cpu = min(os.sched_getaffinity(0))
    ready, done = threading.Event(), threading.Event()

    def body():
        libc = ctypes.CDLL(None)
        libc.prctl(15, b"numa_0_t_99", 0, 0, 0)       # PR_SET_NAME
        os.sched_setaffinity(0, {cpu})                 # this thread only
        ready.set()
        done.wait(5)
    t = threading.Thread(target=body)
    t.start()
    try:
        assert ready.wait(5)
        bound, _ = cc.kt_worker_cpus()
        assert cpu in bound
        assert cc.thread_cpus("numa_0_t_99") == {cpu}
    finally:
        done.set()
        t.join()


@linux
def test_resolve_on_this_machine_never_raises(caplog):
    cpu = cc.resolve_coord_cpu(None, cpuinfer_threads=2, log=cc.logger)
    assert cpu == -1 or cpu in cc.read_topology().allowed
    assert cc.resolve_coord_cpu(-1, cpuinfer_threads=2) == -1
    assert cc.resolve_coord_cpu(0, cpuinfer_threads=2) == 0          # explicit wins (warned)


# ── Fix 4: start-up probe and fallback to the host-node path ──────────────

from sglang.srt.layers.moe.prism.runtime import flag_sync_setup as fss  # noqa: E402


class ProbeCold:
    """Fake KtColdBackend for setup_flag_sync: start/probe behaviour injected."""

    def __init__(self, start_error=None, probe_result="", probe_error=None, restart_error=None):
        self.start_error, self.probe_result = start_error, probe_result
        self.probe_error, self.restart_error = probe_error, restart_error
        self.on, self.starts, self.stops, self.probes = False, [], 0, 0
        self.cpuinfer = object()

    def flag_sync_start(self, cpu, spin, sleep):
        err = self.start_error if not self.starts else self.restart_error
        self.starts.append(cpu)
        if err:
            raise RuntimeError(err)
        self.on = True

    def flag_sync_probe(self, timeout_ms):
        self.probes += 1
        assert self.on
        if self.probe_error:
            raise RuntimeError(self.probe_error)
        return self.probe_result

    def flag_sync_stop(self):
        self.stops += 1
        self.on = False

    @property
    def flag_sync_on(self):
        return self.on


CFG = SimpleNamespace(flag_sync_cpu=None, cpuinfer_threads=45, flag_sync_spin_us=50000,
                      flag_sync_sleep_us=50)


def run_setup(cold, monkeypatch, caplog):
    import logging

    monkeypatch.setattr(fss, "_warned", False)
    calls = {"resolve": 0, "verify": 0, "monitor": 0}

    def resolve(configured, **kw):
        calls["resolve"] += 1
        return 45

    def verify(cpu, **kw):
        calls["verify"] += 1

    def monitor(ci):
        calls["monitor"] += 1
        return "monitor"
    log = logging.getLogger("test_flag_setup")
    with caplog.at_level(logging.INFO, logger="test_flag_setup"):
        st = fss.setup_flag_sync(cold, CFG, None, log, resolve=resolve, verify=verify, monitor_factory=monitor)
    return st, calls


def test_probe_pass_selects_flag_sync(monkeypatch, caplog):
    cold = ProbeCold()
    st, calls = run_setup(cold, monkeypatch, caplog)
    assert st.dispatch == "flag_sync" and st.coord_cpu == 45 and st.monitor == "monitor"
    assert cold.starts == [-1, 45] and cold.stops == 1 and cold.on    # probed unpinned, restarted pinned
    assert calls == {"resolve": 1, "verify": 1, "monitor": 1}
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("cold,why", [
    (ProbeCold(start_error="flag_sync: libcuda stream memop entry points not found"), "entry points not found"),
    (ProbeCold(start_error="SGLANG_PRISM_FLAG_SYNC=1 needs a kt_kernel built with flag-sync"), "kt_kernel built"),
    (ProbeCold(probe_result="device attribute CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS is 0 "
                            "(stream memops not supported)"), "CAN_USE_STREAM_MEM_OPS is 0"),
    (ProbeCold(probe_result="GPU round trip did not complete within 3000 ms"), "within 3000 ms"),
    (ProbeCold(probe_result="flag_sync: cuStreamWriteValue32(done) failed, CUresult 801"), "CUresult 801"),
    (ProbeCold(probe_error="boom"), "probe failed (boom)"),
    (ProbeCold(restart_error="cuMemHostAlloc failed"), "could not restart"),
], ids=["missing_symbols", "old_kt", "capability_absent", "timeout", "enqueue_error", "probe_raises",
        "restart_fails"])
def test_probe_failure_falls_back_to_host_nodes(cold, why, monkeypatch, caplog):
    st, calls = run_setup(cold, monkeypatch, caplog)
    assert st.dispatch == "host_nodes" and why in st.reason and st.monitor is None
    assert not cold.on                                   # no spinning coordinator left behind
    assert calls["monitor"] == 0
    if not cold.restart_error:
        assert calls["resolve"] == 0                     # no core is picked for a failed probe
    warns = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warns) == 1
    w = warns[0]
    assert "flag-sync is NOT usable on this GPU/driver" in w and why in w
    assert "host-node (cudaLaunchHostFunc) path" in w and "slower" in w and "Unset SGLANG_PRISM_FLAG_SYNC" in w


def test_fallback_warning_once_per_process(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(fss, "_warned", False)
    log = logging.getLogger("test_flag_setup_once")
    with caplog.at_level(logging.WARNING, logger="test_flag_setup_once"):
        for _ in range(3):
            fss.setup_flag_sync(ProbeCold(probe_result="timeout"), CFG, None, log)
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1


def test_cold_backend_probe_on_old_kt_build():
    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend

    kt = KtColdBackend.__new__(KtColdBackend)
    kt.cpuinfer = SimpleNamespace()
    assert "no flag-sync start-up probe" in kt.flag_sync_probe()
    kt.flag_sync_stop()                                  # no-op without the method
    kt.cpuinfer = SimpleNamespace(flag_probe=lambda ms: "" if ms == 3000 else "x")
    assert kt.flag_sync_probe() == ""
