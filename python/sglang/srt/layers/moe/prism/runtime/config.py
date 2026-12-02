"""Lazy environment configuration for the Prism MoE integration.

Reads stay at their original lifecycle boundaries; constructing this object does
not parse, validate or snapshot the environment. In particular, unused settings
must not fail startup. Preserve the historical bool/empty-string conventions.
No torch, CUDA, kt-kernel or SGLang runtime imports belong in this module.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Optional

_ENV_PLAN = "SGLANG_PRISM_PLAN"
_ENV_MAX_TOKENS = "SGLANG_PRISM_MAX_TOKENS"
_ENV_CPUINFER = "SGLANG_PRISM_CPUINFER_THREADS"
# 실험 노브: 콤마 구분 NUMA node id 리스트 (예: "1" = node 1 단독).
# 설정 시 subpool을 그 노드들에만 만들고, plan의 shard "node i"는
# i번째 서브풀(= 리스트의 i번째 실제 노드)로 매핑된다. 미설정 = 전 노드.
_ENV_NUMA_MAP = "SGLANG_PRISM_NUMA_MAP"
# eager에서도 cold submit/sync를 stream host node로 보내는 opt-in.
# (graph 경로는 env와 무관하게 항상 stream 통합 — executor 참조.)
_ENV_COLD_STREAM = "SGLANG_PRISM_COLD_STREAM"
# prefill grouped GEMM 임계 M (미설정 = executor 기본값). 벤치·회귀 비교용 노브.
_ENV_GROUPED_MIN_M = "SGLANG_PRISM_GROUPED_MIN_M"
# grouped 경로에서 hot/warm 스트림 분리 (기본 1). "0"으로 끄면 직렬 발행.
_ENV_SPLIT_STREAMS = "SGLANG_PRISM_SPLIT_STREAMS"
# 이 M 이상의 prefill에서 cold를 GPU가 packed slab 제자리 읽기로 계산.
# 미설정 = executor.COLD_GPU_MIN_M(실측 교차점), "0" = 끔 (slab host-register도 안 함
# — 등록은 cold 전량을 pinned로 만들어 프로세스 수명 동안 잠근다).
_ENV_COLD_GPU_MIN_M = "SGLANG_PRISM_COLD_GPU_MIN_M"
# cold hybrid: cold GPU 조건에서 expert의 이 비율만 GPU, 나머지 CPU 동시 계산 (미설정 = 끔).
_ENV_COLD_HYBRID_FRAC = "SGLANG_PRISM_COLD_HYBRID_FRAC"
# warm을 kt 포맷 slab(pinned) 한 벌로 (row-major pinned 대신). GPU는 packed GEMV /
# cold-layout grouped로 읽는다. bf16은 기본 ON; GPU view가 필요하다.
_ENV_WARM_KT = "SGLANG_PRISM_WARM_KT"
# 명시적 실험 override: 이 M 이상 warm CPU. bf16 미설정 기본은 1 < M < 1536 CPU.
_ENV_WARM_CPU_MIN_M = "SGLANG_PRISM_WARM_CPU_MIN_M"
_ENV_WARM_CPU_MAX_M = "SGLANG_PRISM_WARM_CPU_MAX_M"
# cold를 전용 stream + 플래그 wait로 (블로킹 콜백 없음). eager 전용. hybrid와 동시 불가.
_ENV_COLD_ASYNC = "SGLANG_PRISM_COLD_ASYNC"
# cold submit/sync host node를 곁 스트림에 얹는다 (P2). graph decode에서
# sync가 hot/warm 커널 완료를 기다리던 가짜 의존을 끊는다 — 실측 down phase −31%.
_ENV_COLD_SPLIT = "SGLANG_PRISM_COLD_SPLIT"
# Flag-sync (kt cpu_backend/flag_sync.h): in graph decode, replace the kt submit/sync host nodes with
# stream write/wait memops and a busy-polling coordinator thread. 1 = on (default off).
# Any coordinator error is fatal and shuts the server down (runtime/flag_monitor.py): a kt task exception,
# or a kt watchdog release (KT_FLAG_TIMEOUT_MS, read by kt, default 10000 ms, 0 = off: a site running or
# a doorbell unanswered longer than that gets `done` written by the watchdog so the GPU cannot hang; the
# step's partial is then wrong and the stuck task keeps running, so the server stops instead of serving).
_ENV_FLAG_SYNC = "SGLANG_PRISM_FLAG_SYNC"
# CPU the coordinator is pinned to. Unset or "auto" = chosen at start-up (runtime/coord_cpu.py: not a
# kt worker CPU, not a server CPU or its SMT sibling, idle now); N = pin to CPU N; -1 = unpinned.
_ENV_FLAG_SYNC_CPU = "SGLANG_PRISM_FLAG_SYNC_CPU"
# Busy-poll this long after the last doorbell, then poll with short sleeps (idle server = idle core).
_ENV_FLAG_SYNC_SPIN_US = "SGLANG_PRISM_FLAG_SYNC_SPIN_US"
_ENV_FLAG_SYNC_SLEEP_US = "SGLANG_PRISM_FLAG_SYNC_SLEEP_US"
# 로딩 훅(process_weights_after_loading)의 torch intra-op 스레드 수. model_runner가
# load_model 진입부에서 전역 1로 고정하는데(평범한 로딩의 memcpy 스레드 경합 방지),
# prism의 훅은 memcpy가 아니라 층당 3.4 GB를 훑는 K-슬라이스 repack이라 그 값이
# 그대로 병목이 된다 (실측 1스레드 4.0 s vs 16스레드 0.87 s = 4.7×).
# 미설정 = 물리 코어 수(HT 제외). cold_load 시점의 kt 워커들은 50 ms 뒤 condvar에서
# 잠들므로(worker_pool.cpp) prepare 구간에 코어를 다 써도 경합하지 않는다.
_ENV_LOAD_THREADS = "SGLANG_PRISM_LOAD_THREADS"
# effective sparsity 실측 (mask_stats.py): 출력 json 경로. sparse plan + eager decode에서만 값이 쌓인다.
_ENV_MASK_STATS = "SGLANG_PRISM_MASK_STATS"
_ENV_MASK_STATS_EVERY = "SGLANG_PRISM_MASK_STATS_EVERY"
# NaN 진단: 층 입력/act의 유한성을 prefill 포함해 검사 (층당 GPU 리덕션 + 동기).
_ENV_MASK_STATS_NANPROBE = "SGLANG_PRISM_MASK_STATS_NANPROBE"
# JSON path for the threshold controller's per-window (alpha, sparsity) report, written at exit.
_ENV_THR_CTRL_LOG = "SGLANG_PRISM_THR_CTRL_LOG"
# Decode routing recorder (route_stats.py): output .pt path. Graph-safe device counters,
# flushed on each eager prefill. Default off.
_ENV_ROUTE_STATS = "SGLANG_PRISM_ROUTE_STATS"
# Ring-buffer length (decode tokens) of the per-token top-k trace; 0 = counters only.
_ENV_ROUTE_STATS_TRACE = "SGLANG_PRISM_ROUTE_STATS_TRACE"
# mask_stats: also write per-(layer, expert, pair) survival counters in the planner's SURV
# format (profiler/scripts/surv_to_sparsity.py). Needs SGLANG_PRISM_MASK_STATS + eager decode.
_ENV_MASK_STATS_SURV = "SGLANG_PRISM_MASK_STATS_SURV"
# Per-turn row-level re-plan (turn_replan.py). GB of VRAM for the delta tier; unset/0 = off.
_ENV_REPLAN_GB = "SGLANG_PRISM_REPLAN_GB"
# npz from build_replan_asset.py (v4 Pareto sets, calibration prior, block order, base tiers). Required.
_ENV_REPLAN_ASSET = "SGLANG_PRISM_REPLAN_ASSET"
# HF checkpoint dir the migration reads blocks from. Required.
_ENV_REPLAN_CKPT = "SGLANG_PRISM_REPLAN_CKPT"
# 0 = keep the load-time (calibration prior) delta content, no per-turn solve (static control).
_ENV_REPLAN_TURN = "SGLANG_PRISM_REPLAN_TURN"
# Weight of the calibration prior in the session routing estimate, in tokens (n0, default 512).
_ENV_REPLAN_PRIOR_TOKENS = "SGLANG_PRISM_REPLAN_PRIOR_TOKENS"
# JSONL path: one stats row per applied job (unset = log line only).
_ENV_REPLAN_LOG = "SGLANG_PRISM_REPLAN_LOG"
# Tests: stop re-planning after N jobs (the load-time fill is job 1); dump the delta placement (JSON) after each apply.
_ENV_REPLAN_MAX_JOBS = "SGLANG_PRISM_REPLAN_MAX_JOBS"
_ENV_REPLAN_DUMP = "SGLANG_PRISM_REPLAN_DUMP"
# Every other turn re-plan setting below is read once, by PrismEnvConfig.replan_settings(), when the
# re-planner is built; turn_replan.py itself reads no environment.
# 1 = any re-plan failure (failed job, hook exception, failed load-time fill, async-apply fallback, decode CUDA
# graphs disabled at start-up) stops the server through runtime/flag_monitor.terminate_server. Default 0: log
# one WARNING, keep serving (re-plan off after a hook failure or with eager decode; a failed job only drops that
# job). Benchmarks set 1. A failure inside an apply is fatal in both modes (the placement would be inconsistent).
_ENV_REPLAN_STRICT = "SGLANG_PRISM_REPLAN_STRICT"
# MB of host-to-device copy one per-turn job may move (default 1024); the load-time fill is unbounded.
_ENV_REPLAN_MAX_JOB_MB = "SGLANG_PRISM_REPLAN_MAX_JOB_MB"
# Default (sync) apply: layers switched per decode step, bounding the per-step stall (default 6; 0 = all).
_ENV_REPLAN_LAYERS_PER_STEP = "SGLANG_PRISM_REPLAN_LAYERS_PER_STEP"
# Weight of one prefill token relative to one decode token in the session routing estimate (default 1.0).
_ENV_REPLAN_W_PREFILL = "SGLANG_PRISM_REPLAN_W_PREFILL"
# 1 = take an expert whose cold rows are all in the delta tier off kt in decode via kt's per-expert mask.
# Default 0: in the current kt build that mask has no effect on the MXFP4 tile cold class (kt partials are
# identical with the mask all 0 and all 1), so it skips nothing and a "kt" skip count would be misleading.
# Enabling it needs kt to honour the per-expert mask in the MXFP4 tile cold kernel (decode, M = 1).
_ENV_REPLAN_KT_SKIP = "SGLANG_PRISM_REPLAN_KT_SKIP"
# 1 (default) = an expert whose warm rows of a phase are all in the delta tier gets the empty dummy id in
# that phase's warm GEMV; 0 = it stays on the warm path with its promoted rows masked.
_ENV_REPLAN_WARM_SKIP = "SGLANG_PRISM_REPLAN_WARM_SKIP"
# Planner scan cost of a promoted row that its static tier still scans (masked by a NaN score), in ns per KB
# of the row's dense MXFP4 bytes (default 2.0). The default is one machine's measurement, taken with a
# fixed-cost decode microbenchmark: the time masked rows still cost in the static-tier GEMV, divided by
# their dense bytes. It depends on the GPU and the kernel build; re-measure before relying on it elsewhere.
_ENV_REPLAN_SCAN_NS_PER_KB = "SGLANG_PRISM_REPLAN_SCAN_NS_PER_KB"
# Tests only: 1 = do not poison the static rows of promoted blocks (negative control: rows run twice).
_ENV_REPLAN_DEBUG_NOPOISON = "SGLANG_PRISM_REPLAN_DEBUG_NOPOISON"
# Where a job reads the promoted blocks that come from the cold tier: auto (default) = kt's in-memory cold slab
# when its layout is known (cold_slab_reader.py: kt_tile_k2_mxfp4) and a start-up self-check against the
# checkpoint passes, else the checkpoint (SGLANG_PRISM_REPLAN_CKPT); slab = the slab or start-up fails;
# file = always the checkpoint.  Warm-tier blocks come from the warm store either way.
_ENV_REPLAN_COLD_SOURCE = "SGLANG_PRISM_REPLAN_COLD_SOURCE"
# Overhead controls (ReplanOpts below; all default off = the original behaviour):
# 1 = the staging thread reads with pread + numpy into one pinned buffer (no torch CPU kernels).
_ENV_REPLAN_STAGE_LIGHT = "SGLANG_PRISM_REPLAN_STAGE_LIGHT"
# CPU list ("a-b,c") the staging thread is pinned to; unset = inherit.
_ENV_REPLAN_STAGE_CPUS = "SGLANG_PRISM_REPLAN_STAGE_CPUS"
# nice value of the staging thread (default 0).
_ENV_REPLAN_STAGE_NICE = "SGLANG_PRISM_REPLAN_STAGE_NICE"
# No job while fewer than N decode tokens arrived since the last one (default 0 = always solve). Counts decode
# tokens only, so the first request after a load never starts a job at its prefill end, however long its prompt.
_ENV_REPLAN_MIN_DECODE_TOKENS = "SGLANG_PRISM_REPLAN_MIN_DECODE_TOKENS"
# No job while the new routing evidence a job would use is below N tokens (default 0 = off): decode tokens since
# the last job + SGLANG_PRISM_REPLAN_W_PREFILL x prefill tokens since the last job (the same weighting as the
# routing estimate). A long prompt can start the first job; a tiny warm-up request still starts nothing. Exclusive
# with MIN_DECODE_TOKENS (setting both is an error).
_ENV_REPLAN_MIN_EVIDENCE_TOKENS = "SGLANG_PRISM_REPLAN_MIN_EVIDENCE_TOKENS"
# 1 = the prior-only fill runs when the last layer registers (default: at the first prefill).
_ENV_REPLAN_FILL_AT_LOAD = "SGLANG_PRISM_REPLAN_FILL_AT_LOAD"
# 1 = build a layer's new content on a side stream and switch it at the next step boundary.
_ENV_REPLAN_ASYNC_APPLY = "SGLANG_PRISM_REPLAN_ASYNC_APPLY"
# off | skip | shrink: run a job (or its regions) only if the predicted gain covers the apply cost.
_ENV_REPLAN_GATE = "SGLANG_PRISM_REPLAN_GATE"
# "fix_s,per_gb" apply cost model of the gate (default: APPLY_COST_SYNC / APPLY_COST_ASYNC below).
_ENV_REPLAN_APPLY_COST = "SGLANG_PRISM_REPLAN_APPLY_COST"
# session | next: decode tokens a job's placement is expected to serve (gate horizon).
_ENV_REPLAN_GATE_HORIZON = "SGLANG_PRISM_REPLAN_GATE_HORIZON"
# Initial value of the decode-tokens-between-jobs EMA (default 200, see ReplanOpts.horizon_init).
_ENV_REPLAN_GATE_HORIZON_INIT = "SGLANG_PRISM_REPLAN_GATE_HORIZON_INIT"
# 1 = after a gated-out job the next solve waits for EMA x 2^k new decode tokens.
_ENV_REPLAN_BACKOFF = "SGLANG_PRISM_REPLAN_BACKOFF"
# 1 = prefill computes experts whose host rows are all in the delta tier from VRAM.
_ENV_REPLAN_PREFILL_VRAM = "SGLANG_PRISM_REPLAN_PREFILL_VRAM"

# Measured apply cost of the benefit gate, (fixed s per job, s per GB of host-to-device copy).
# Sync apply: a least-squares fit of apply time on H2D bytes over 137 jobs of a multi-turn agent-session
# replay gives 0.40 s + 0.22 s/GB; regressing decode time on apply steps puts the real decode cost 15%
# higher (79 ms per apply step vs 69 ms of logged apply time), hence 0.46 + 0.25.
APPLY_COST_SYNC = (0.46, 0.25)
# Async apply: not measured yet. Estimate: ~43 layer switches x ~1 ms of host work, plus the H2D sharing
# PCIe with the decode's warm reads (~1 GB at ~25 GB/s, rounded to 0.05 s/GB).
APPLY_COST_ASYNC = (0.05, 0.05)


def parse_cpus(spec: str | None):
    """'92-93,95' -> {92, 93, 95}; empty / None -> None."""
    if not spec:
        return None
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out or None


@dataclass
class ReplanOpts:
    """Overhead controls of the turn re-plan (turn_replan.py docstring).  Every default keeps the original
    behaviour; the stats row gains extra fields only when one differs from its default."""
    stage_light: bool = False
    stage_cpus: Optional[set] = None
    stage_nice: int = 0
    min_decode_tokens: int = 0
    min_evidence_tokens: int = 0           # decode + w_prefill x prefill tokens since the last job
    fill_at_load: bool = False
    async_apply: bool = False
    gate: str = "off"                      # off | skip | shrink
    apply_cost: tuple = APPLY_COST_SYNC
    horizon: str = "session"               # session: max(EMA tokens between jobs, decode tokens so far) | next
    # decode tokens between jobs before the first measurement: mean of the replay logs behind
    # APPLY_COST_SYNC (~6800 decode tokens over 34 jobs)
    horizon_init: float = 200.0
    backoff: bool = False
    prefill_vram: bool = False             # prefill reads fully promoted experts from the delta tier

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ReplanOpts":
        env = os.environ if env is None else env
        g = lambda k, d="": env.get(k, d)
        async_apply = g(_ENV_REPLAN_ASYNC_APPLY, "0") == "1"
        cost = g(_ENV_REPLAN_APPLY_COST)
        if cost:
            fix, per_gb = (float(x) for x in cost.split(","))
        else:
            fix, per_gb = APPLY_COST_ASYNC if async_apply else APPLY_COST_SYNC
        gate = g(_ENV_REPLAN_GATE, "off") or "off"
        if gate not in ("off", "skip", "shrink"):
            raise ValueError(f"{_ENV_REPLAN_GATE}={gate!r}: expected off, skip or shrink")
        min_dec = int(g(_ENV_REPLAN_MIN_DECODE_TOKENS, "0") or 0)
        min_ev = int(g(_ENV_REPLAN_MIN_EVIDENCE_TOKENS, "0") or 0)
        if min_dec > 0 and min_ev > 0:
            raise ValueError(f"{_ENV_REPLAN_MIN_DECODE_TOKENS} and {_ENV_REPLAN_MIN_EVIDENCE_TOKENS} are exclusive: "
                             f"set one (MIN_EVIDENCE_TOKENS also counts the prompt, weighted by W_PREFILL)")
        horizon = g(_ENV_REPLAN_GATE_HORIZON, "session") or "session"
        if horizon not in ("session", "next"):
            raise ValueError(f"{_ENV_REPLAN_GATE_HORIZON}={horizon!r}: expected session or next")
        return cls(stage_light=g(_ENV_REPLAN_STAGE_LIGHT, "0") == "1", stage_cpus=parse_cpus(g(_ENV_REPLAN_STAGE_CPUS)),
                   stage_nice=int(g(_ENV_REPLAN_STAGE_NICE, "0") or 0),
                   min_decode_tokens=min_dec, min_evidence_tokens=min_ev,
                   fill_at_load=g(_ENV_REPLAN_FILL_AT_LOAD, "0") == "1", async_apply=async_apply, gate=gate,
                   apply_cost=(fix, per_gb), horizon=horizon,
                   horizon_init=float(g(_ENV_REPLAN_GATE_HORIZON_INIT, "200") or 200),
                   backoff=g(_ENV_REPLAN_BACKOFF, "0") == "1",
                   prefill_vram=g(_ENV_REPLAN_PREFILL_VRAM, "0") == "1")


@dataclass
class ReplanSettings:
    """Every turn re-plan knob, passed into TurnReplanner / IncSolver as arguments (the env names are above)."""
    opts: ReplanOpts = field(default_factory=ReplanOpts)
    strict: bool = False
    max_job_mb: float = 1024.0
    layers_per_step: int = 6
    w_prefill: float = 1.0
    kt_skip: bool = False
    warm_skip: bool = True
    scan_ns_per_kb: float = 2.0
    debug_nopoison: bool = False
    cold_source: str = "auto"          # auto | slab | file (SGLANG_PRISM_REPLAN_COLD_SOURCE)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ReplanSettings":
        env = os.environ if env is None else env
        cold_source = (env.get(_ENV_REPLAN_COLD_SOURCE, "auto") or "auto").strip().lower()
        if cold_source not in ("auto", "slab", "file"):
            raise ValueError(f"{_ENV_REPLAN_COLD_SOURCE}={cold_source!r}: expected auto, slab or file")
        return cls(opts=ReplanOpts.from_env(env), cold_source=cold_source,
                   strict=env.get(_ENV_REPLAN_STRICT, "0") == "1",
                   max_job_mb=float(env.get(_ENV_REPLAN_MAX_JOB_MB, "1024")),
                   layers_per_step=int(env.get(_ENV_REPLAN_LAYERS_PER_STEP, "6")),
                   w_prefill=float(env.get(_ENV_REPLAN_W_PREFILL, "1.0")),
                   kt_skip=env.get(_ENV_REPLAN_KT_SKIP, "0") == "1",
                   warm_skip=env.get(_ENV_REPLAN_WARM_SKIP, "1") == "1",
                   scan_ns_per_kb=float(env.get(_ENV_REPLAN_SCAN_NS_PER_KB, "2.0")),
                   debug_nopoison=env.get(_ENV_REPLAN_DEBUG_NOPOISON) == "1")



class PrismEnvConfig:
    """Typed access to live settings, or an injected mapping for CPU-only tests."""

    def __init__(self, environ: Mapping[str, str] | None = None,
                 cpu_count: Callable[[], int | None] | None = None):
        self._environ = environ
        self._cpu_count = cpu_count

    @property
    def env(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    @property
    def plan_path(self) -> str:
        return self.env[_ENV_PLAN]

    @property
    def enabled(self) -> bool:
        return bool(self.env.get(_ENV_PLAN))

    @property
    def max_tokens(self) -> int:
        return int(self.env.get(_ENV_MAX_TOKENS, "4096"))

    def _cores(self) -> int:
        return (self._cpu_count or os.cpu_count)() or 4

    def load_threads(self) -> int:
        default = max(1, self._cores() // 2)
        return max(1, int(self.env.get(_ENV_LOAD_THREADS, str(default))))

    @property
    def cpuinfer_threads(self) -> int:
        default = max(2, self._cores() // 2 - 2)
        return int(self.env.get(_ENV_CPUINFER, str(default)))

    @property
    def numa_map_raw(self) -> str | None:
        return self.env.get(_ENV_NUMA_MAP)

    @staticmethod
    def parse_numa_map(raw: str) -> list[int]:
        return [int(x) for x in raw.split(",")]

    def hybrid_local_node(self, physical_node: int) -> int:
        raw = self.numa_map_raw
        if raw:
            nodes = self.parse_numa_map(raw)
            return nodes.index(physical_node) if physical_node in nodes else 0
        return physical_node

    @property
    def grouped_min_m_raw(self) -> str | None:
        return self.env.get(_ENV_GROUPED_MIN_M)

    @staticmethod
    def parse_grouped_min_m(raw: str | None) -> int | None:
        return None if raw is None else int(raw)

    def cold_gpu_min_m(self, default: Callable[[str | None], int | None]) -> int | None:
        raw = self.env.get(_ENV_COLD_GPU_MIN_M)
        if raw is None:
            return default(self.grouped_min_m_raw)
        value = int(raw)
        return None if value <= 0 else value

    def warm_kt_enabled(self, format_name: str, cold_gpu_min_m: Callable[[], int | None],
                        *, has_cold: bool = True, all_proj_warm: bool = True) -> bool:
        # Keep evaluation before the explicit override, including short circuiting.
        auto = (format_name == "bf16" and cold_gpu_min_m() is not None
                and has_cold and all_proj_warm)
        return self.env.get(_ENV_WARM_KT, "1" if auto else "0") == "1"

    @property
    def cold_stream(self) -> bool:
        return self.env.get(_ENV_COLD_STREAM) == "1"

    @property
    def split_streams(self) -> bool:
        return self.env.get(_ENV_SPLIT_STREAMS, "1") != "0"

    @property
    def cold_hybrid_frac(self) -> tuple[float, ...] | None:
        raw = self.env.get(_ENV_COLD_HYBRID_FRAC)
        return tuple(float(v) for v in raw.split(",")) if raw else None

    @property
    def hybrid_mask(self) -> bool:
        # Presence/truthiness only: do not eagerly parse a fraction for the backend.
        return bool(self.env.get(_ENV_COLD_HYBRID_FRAC))

    @property
    def warm_cpu_min_m(self) -> int | None:
        raw = self.env.get(_ENV_WARM_CPU_MIN_M)
        return int(raw) if raw else None

    def warm_cpu_max_m(self, format_name: str, default: int) -> int | None:
        if format_name == "bf16" and not self.env.get(_ENV_WARM_CPU_MIN_M):
            return int(self.env.get(_ENV_WARM_CPU_MAX_M, default))
        return None

    @property
    def cold_async(self) -> bool:
        return self.env.get(_ENV_COLD_ASYNC) == "1"

    @property
    def cold_split(self) -> bool:
        return self.env.get(_ENV_COLD_SPLIT) == "1"

    @property
    def flag_sync(self) -> bool:
        return self.env.get(_ENV_FLAG_SYNC) == "1"

    @property
    def flag_sync_cpu(self) -> int | None:
        """None = choose automatically (unset, empty or "auto"); -1 = unpinned; N = CPU N."""
        raw = self.env.get(_ENV_FLAG_SYNC_CPU, "").strip()
        if raw.lower() in ("", "auto"):
            return None
        return int(raw)

    @property
    def flag_sync_spin_us(self) -> int:
        return int(self.env.get(_ENV_FLAG_SYNC_SPIN_US, "50000"))

    @property
    def flag_sync_sleep_us(self) -> int:
        return int(self.env.get(_ENV_FLAG_SYNC_SLEEP_US, "50"))

    @property
    def mask_stats_path(self) -> str | None:
        return self.env.get(_ENV_MASK_STATS)

    @property
    def mask_stats_every(self) -> int:
        return int(self.env.get(_ENV_MASK_STATS_EVERY, "16"))

    @property
    def mask_stats_nan_probe(self) -> bool:
        return self.env.get(_ENV_MASK_STATS_NANPROBE) == "1"

    @property
    def thr_ctrl_log_path(self) -> str | None:
        return self.env.get(_ENV_THR_CTRL_LOG)

    @property
    def route_stats_path(self) -> str | None:
        return self.env.get(_ENV_ROUTE_STATS) or None

    @property
    def route_stats_trace(self) -> int:
        return int(self.env.get(_ENV_ROUTE_STATS_TRACE, "0"))

    @property
    def mask_stats_surv_path(self) -> str | None:
        return self.env.get(_ENV_MASK_STATS_SURV) or None

    @property
    def replan_gb(self) -> float:
        return float(self.env.get(_ENV_REPLAN_GB, "0") or 0)

    @property
    def replan_asset(self) -> str | None:
        return self.env.get(_ENV_REPLAN_ASSET)

    @property
    def replan_ckpt(self) -> str | None:
        return self.env.get(_ENV_REPLAN_CKPT)

    @property
    def replan_turn(self) -> bool:
        return self.env.get(_ENV_REPLAN_TURN, "1") == "1"

    @property
    def replan_prior_tokens(self) -> float:
        return float(self.env.get(_ENV_REPLAN_PRIOR_TOKENS, "512"))

    @property
    def replan_log(self) -> str | None:
        return self.env.get(_ENV_REPLAN_LOG)

    @property
    def replan_max_jobs(self) -> int:
        return int(self.env.get(_ENV_REPLAN_MAX_JOBS, "0") or 0)

    @property
    def replan_dump(self) -> str | None:
        return self.env.get(_ENV_REPLAN_DUMP)

    def replan_settings(self) -> ReplanSettings:
        """All other SGLANG_PRISM_REPLAN_* knobs, parsed (and GATE validated) when the re-planner is built."""
        return ReplanSettings.from_env(self.env)
