"""Prism의 sglang 접점 — quant-method wrapper (S7).

차단선 (설계 문서): FusedMoE 위로는 Prism을 모른다. 이 모듈이 유일한
등록 지점이며, 활성화는 env `SGLANG_PRISM_PLAN=<plan.json>` 로만 된다.

kt(KTEPWrapperMethod)와 달리 **상속하지 않는 standalone method**다 —
조사 결과(2026-08-20) kt의 장부는 GPU/CPU "expert 단위" 분할용이고, kt의
CPU weight는 디스크 사전 변환 파일에서 오므로(full 텐서가 프로세스에 없음)
Prism의 "full 텐서 로드 → K-슬라이스 → 주입" 흐름과 겹치는 재사용 면이
없다. 대신 이 method는:

  create_weights: full expert weight를 **CPU 파라미터**로 할당 (sglang
    weight_loader가 그대로 채움 — GPU 메모리 안 씀)
  process_weights_after_loading: 슬라이스(prepare_layer_weights) →
    cold 주입(KtColdBackend) → executor 등록 → CPU 파라미터 해제
    (full 텐서 소멸 — 계약 ③)
  apply: executor.run_layer 위임 한 줄

TP: MoE-TP owner(rank 0)만 expert를 갖고 나머지 rank는 0을 낸다 (is_tp_owner 참조,
2026-09-06 — K3를 GPU 2장 dense + CPU expert로 돌리기 위해). `SGLANG_PRISM_TP_SHARD=1`이면
대신 모든 rank가 expert를 intermediate 축으로 1/size씩 나눠 갖는다 (tp_shard.py). EP(a2a)는 미지원. batch size 제약은 없다 — GPU 티어가 pair-native가 되면서
그룹 조성의 host 결정이 사라졌고, eager·캡처·prefill이 모두 같은 경로다
(2026-08-25). executor가 캡처 구간을 자동 감지해 cold를 stream 통합
(kt host node)으로 돌린다.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.srt.layers.moe.prism.activation import Activation
from sglang.srt.layers.moe.prism.plan import Plan, PlanError, Proj, Tier, parse_plan, validate_static
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase

logger = logging.getLogger(__name__)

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
# cold-layout grouped로 읽는다. cold GPU view가 필요하다 (COLD_GPU_MIN_M=0이면 불가).
_ENV_WARM_KT = "SGLANG_PRISM_WARM_KT"
# warm-kt 모드에서 이 M 이상의 prefill은 warm을 CPU(warm-kt 인스턴스)가 계산 (미설정 = GPU).
_ENV_WARM_CPU_MIN_M = "SGLANG_PRISM_WARM_CPU_MIN_M"
# cold를 전용 stream + 플래그 wait로 (블로킹 콜백 없음). eager 전용. hybrid와 동시 불가.
_ENV_COLD_ASYNC = "SGLANG_PRISM_COLD_ASYNC"
# cold submit/sync host node를 곁 스트림에 얹는다 (P2). graph decode에서
# sync가 hot/warm 커널 완료를 기다리던 가짜 의존을 끊는다 — 실측 down phase −31%.
_ENV_COLD_SPLIT = "SGLANG_PRISM_COLD_SPLIT"
# 로딩 훅(process_weights_after_loading)의 torch intra-op 스레드 수. model_runner가
# load_model 진입부에서 전역 1로 고정하는데(평범한 로딩의 memcpy 스레드 경합 방지),
# prism의 훅은 memcpy가 아니라 층당 3.4 GB를 훑는 K-슬라이스 repack이라 그 값이
# 그대로 병목이 된다 (실측 1스레드 4.0 s vs 16스레드 0.87 s = 4.7×).
# 미설정 = 물리 코어 수(HT 제외). cold_load 시점의 kt 워커들은 50 ms 뒤 condvar에서
# 잠들므로(worker_pool.cpp) prepare 구간에 코어를 다 써도 경합하지 않는다.
_ENV_LOAD_THREADS = "SGLANG_PRISM_LOAD_THREADS"
# 읽기와 layer 등록을 겹친다 (opt-in). 한 layer의 routed expert 텐서가 전부 채워진 시점에
# 그 layer의 process_weights_after_loading을 background thread 하나에서 바로 돌린다 —
# 나머지 shard를 읽는 동안 등록이 진행되고, 원본(full) 텐서도 그때 풀려 host peak가 내려간다.
# 미설정이면 기존 동작(전부 읽은 뒤 순서대로 등록) 그대로다.
_ENV_STREAM_REGISTER = "SGLANG_PRISM_STREAM_REGISTER"
# effective sparsity 실측 (mask_stats.py): 출력 json 경로. sparse plan + eager decode에서만 값이 쌓인다.
_ENV_MASK_STATS = "SGLANG_PRISM_MASK_STATS"
_ENV_MASK_STATS_EVERY = "SGLANG_PRISM_MASK_STATS_EVERY"
# NaN 진단: 층 입력/act의 유한성을 prefill 포함해 검사 (층당 GPU 리덕션 + 동기).
_ENV_MASK_STATS_NANPROBE = "SGLANG_PRISM_MASK_STATS_NANPROBE"


def _load_threads() -> int:
    default = max(1, (os.cpu_count() or 4) // 2)
    return max(1, int(os.environ.get(_ENV_LOAD_THREADS, str(default))))


def _tp_shard_cold_placement(rank: int, size: int) -> tuple[int, int]:
    """TP shard에서 이 rank의 cold pool 자리 (node, slot) (tp_shard.cold_placement_for_rank)."""
    from sglang.srt.layers.moe.prism.numa import gpu_numa_node, numa_node_count
    from sglang.srt.layers.moe.prism.tp_shard import cold_placement_for_rank

    gpu_nodes = None
    try:
        # TP rank r의 device는 rank 0의 device + r이다 (sglang이 gpu_id를 rank 순으로 준다).
        base = torch.cuda.current_device() - rank
        if base >= 0 and base + size <= torch.cuda.device_count():
            gpu_nodes = [gpu_numa_node(base + r) for r in range(size)]
    except Exception:
        gpu_nodes = None
    return cold_placement_for_rank(rank, size, numa_node_count(), gpu_nodes)


def _hybrid_local_node(device) -> int:
    from sglang.srt.layers.moe.prism.numa import gpu_numa_node

    if _RUNTIME is not None and _RUNTIME.tp_shard is not None:
        # TP shard의 cold pool은 node 한 칸이다 — plan shard 인덱스는 0뿐이다.
        return 0
    phys = gpu_numa_node(device)
    numa_map = os.environ.get(_ENV_NUMA_MAP)
    if numa_map:
        nodes = [int(x) for x in numa_map.split(",")]
        return nodes.index(phys) if phys in nodes else 0
    return phys


def _cold_gpu_min_m():
    from sglang.srt.layers.moe.prism.executor import PrismExecutor

    raw = os.environ.get(_ENV_COLD_GPU_MIN_M)
    if raw is None:
        # 기본값은 스토어 포맷이 정한다 (bf16: 실측 교차점, mxfp4/fp8: grouped 경계 = CPU prefill 없음).
        gmin = os.environ.get(_ENV_GROUPED_MIN_M)
        return _get_runtime().fmt.default_cold_gpu_min_m(
            PrismExecutor.COLD_GPU_MIN_M,
            PrismExecutor.GROUPED_MIN_M if gmin is None else int(gmin))
    v = int(raw)
    return None if v <= 0 else v


def _sglang_capture_mode() -> bool:
    """sglang CudaGraphRunner.capture() 구간(캡처 전 워밍업 2회 포함) 감지.

    executor의 graph-safe 경로 선택 입력으로 주입된다 — 워밍업 run도 graph
    경로를 타야 gather jit compile 같은 lazy init이 캡처 밖에서 끝난다.
    외부 시스템(runner) 접촉은 조립 지점인 이 모듈에 둔다; import 실패
    (runner 미탑재 경량 환경)는 False = "캡처 구간 아님"으로 처리한다.
    """
    try:
        from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode
    except Exception:
        return False
    return get_is_capture_mode()


class _PrismRuntime:
    """프로세스 전역 1벌: plan + resources + cold backend + executor.

    (kt의 SharedStagingBuffer/SharedFullContext와 같은 배치 — apply는
    per-layer 호출이라 cross-layer 상태를 전역이 들어야 한다)
    """

    def __init__(self, plan: Plan, calib=None, tp_shard=None, inter_full: Optional[int] = None):
        from sglang.srt.layers.moe.prism.kernels import gpu_store_format

        self.plan = plan
        # MoE-TP shard (tp_shard.py): (rank, size) 또는 None. 켜져 있으면 plan·calib은 이미 이 rank의
        # 것이고(intermediate가 1/size), inter_full이 모델의 원래 intermediate다 — full weight를
        # 자를 때와 모델 dims를 대조할 때만 쓴다.
        self.tp_shard = tp_shard
        self.inter_full = plan.dims.intermediate_size if inter_full is None else int(inter_full)
        # 스토어 포맷 — plan의 GPU 커널 키가 함의한다 (계약 ①). 파라미터 등록·full 텐서
        # 인출·gather·커널 진입점이 전부 이 객체를 통한다 (formats.py).
        self.fmt = gpu_store_format(plan.kernels.gpu_warm)
        # 모델의 gate/up 활성화 (activation.py: silu[+clamp] | situ). create_moe_runner가 layer의
        # MoeRunnerConfig에서 읽어 채운다 — 전 층 공통 값이라 프로세스 1벌. rejoin#1이 이걸로
        # fp32 합에 활성화를 건다 (DSV4-Flash/GLM: silu limit=10, Qwen: silu, Kimi K3: situ 4/25).
        self.activation: Optional[Activation] = None
        # 모델의 routed_scaling_factor (GLM-5.3 2.5 / DSV4-Flash 1.5). 이것도 create_moe_runner에서만
        # 보인다. 일반 경로에서는 **MoE 러너가** 곱하는데(moe_runner/triton.py:109·164·209,
        # triton_kernels.py:205, flashinfer_cutlass.py:151) prism은 apply를 전유해 러너를 안 쓴다.
        # 모델 쪽 사후 곱셈도 prism에는 걸리지 않는다: deepseek_v2.py의 가드는
        # `not _is_cuda ... or isinstance(KTEPWrapperMethod)`이고(upstream:1021-1027,
        # 포크:810-816) prism은 그 목록에 없으며, maybe_fuse_routed_scale_and_shared_add는
        # 비-fused method에 대해 shared만 더하고 스케일 없이 반환한다
        # (mxfp4_flashinfer_trtllm_moe.py:415-417). 그래서 prism이 직접 곱한다.
        # 정답 규약은 체크포인트 레퍼런스가 정한다: DeepSeek-V4-Flash-0731
        # inference/model.py:588 `weights *= self.route_scale` (Gate.forward 안) —
        # 라우터 가중에 접는 것이고, 곱셈이 선형이므로 expert 가중합 결과에 곱하는 것과 같다.
        self.routed_scaling_factor: Optional[float] = None
        # cold(CPU) 행이 plan 어디에도 없으면 kt 백엔드(스레드풀)를 만들지 않는다 — GPU
        # 스트리밍 전용 plan(mxfp4)에서 idle 워커가 CPU를 점유할 이유가 없다.
        self.has_cold = any(
            plan.expert(l, e).proj(p).has_tier(Tier.COLD)
            for (l, e) in plan.experts for p in Proj
        )
        if self.has_cold:
            # 스토어 포맷과 cold 커널의 호환 (mxfp4 ↔ kt_amx_fp4 / bf16 ↔ kt_*_bf16) — startup에서 즉사.
            self.fmt.check_cold_kernel(plan.kernels.cpu_cold)
        # sparsity 점수·threshold 테이블 (dense plan이면 None). 프로세스에 1벌 —
        # 레이어마다 다시 열면 382MB 자산을 40번 읽게 된다.
        self.calib = calib
        self.max_tokens = int(os.environ.get(_ENV_MAX_TOKENS, "4096"))
        self._resources = None
        self._cold = None
        self._executor = None

    def executor(self, device: torch.device):
        if self._executor is None:
            from sglang.srt.layers.moe.prism.executor import PrismExecutor
            from sglang.srt.layers.moe.prism.kernels import resolve_gpu_kernel
            from sglang.srt.layers.moe.prism.resources import (
                ExecutionResources,
                ResourceSpec,
            )

            resolve_gpu_kernel(self.plan.kernels.gpu_warm)  # 이름 검증
            # 이 포맷의 GEMV/grouped 커널 lazy JIT을 startup으로 앞당긴다 — 첫 호출이 캡처
            # 워밍업이면 컴파일이 캡처 순서에 얽힌다.
            self.fmt.warmup()
            # rejoin Triton 커널도 캡처 워밍업 전에 컴파일한다.
            from sglang.srt.layers.moe.prism.rejoin import warmup as warmup_rejoin

            d = self.plan.dims
            warmup_rejoin(device, d.intermediate_size, d.hidden_size, d.top_k,
                          activation=self.activation)
            spec = ResourceSpec.from_plan(
                self.plan, max_tokens=self.max_tokens, device=device)
            self._resources = ExecutionResources(spec)
            # 조립 지점: env·runner 같은 외부 입력은 전부 여기서 읽어 명시
            # 인자로 주입한다 (executor는 hidden input 없음).
            gmin = os.environ.get(_ENV_GROUPED_MIN_M)
            mask_stats = None
            if os.environ.get(_ENV_MASK_STATS):
                from sglang.srt.layers.moe.prism.mask_stats import MaskStats

                mask_stats = MaskStats(self.plan, self.calib, os.environ[_ENV_MASK_STATS],
                                       every=int(os.environ.get(_ENV_MASK_STATS_EVERY, "16")),
                                       nan_probe=os.environ.get(_ENV_MASK_STATS_NANPROBE) == "1")
            self._executor = PrismExecutor(
                self.plan, self._resources, self.cold() if self.has_cold else None,
                cold_stream=os.environ.get(_ENV_COLD_STREAM) == "1",
                capture_mode_fn=_sglang_capture_mode,
                grouped_min_m=None if gmin is None else int(gmin),
                split_streams=os.environ.get(_ENV_SPLIT_STREAMS, "1") != "0",
                cold_gpu_min_m=_cold_gpu_min_m(),
                cold_hybrid_frac=(tuple(float(v) for v in os.environ[_ENV_COLD_HYBRID_FRAC].split(","))
                                  if os.environ.get(_ENV_COLD_HYBRID_FRAC) else None),
                # plan shard 인덱스 중 GPU-local NUMA 노드: NUMA_MAP이 있으면 그 리스트에서 찾고,
                # 없으면 shard 인덱스 = 물리 노드.
                hybrid_local_node=_hybrid_local_node(device),
                warm_cpu_min_m=(int(os.environ[_ENV_WARM_CPU_MIN_M])
                                if os.environ.get(_ENV_WARM_CPU_MIN_M) else None),
                cold_async=os.environ.get(_ENV_COLD_ASYNC) == "1",
                cold_split=os.environ.get(_ENV_COLD_SPLIT) == "1",
                mask_stats=mask_stats,
            )
        return self._executor

    def cold(self):
        if self._cold is None:
            from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
            from sglang.srt.layers.moe.prism.numa import numa_node_count

            # 기본값 = 물리 코어 − 2 (HT 제외, 메인/tokenizer 여유).
            # 과다구독은 submit/sync 고정비를 폭증시킨다 (실측 2026-08-20:
            # 물리 16코어에 60스레드 → sync 회당 1.85ms, 14스레드 → 0.05ms).
            default_threads = max(2, (os.cpu_count() or 4) // 2 - 2)
            threads = int(os.environ.get(_ENV_CPUINFER, str(default_threads)))
            numa_map = os.environ.get(_ENV_NUMA_MAP)
            if self.tp_shard is not None:
                # rank마다 pool이 하나씩 생긴다. thread 수(env는 머신 전체 값)를 rank 수로 나누고,
                # rank마다 다른 node 하나에 둔다 — kt가 worker를 node 안의 core 번호에 고정하므로
                # 같은 node에 두면 두 process가 같은 core를 쓴다.
                if numa_map:
                    raise PlanError(f"{_ENV_NUMA_MAP} cannot be combined with SGLANG_PRISM_TP_SHARD "
                                    f"(the cold node is chosen per rank)")
                rank, size = self.tp_shard
                threads = max(1, threads // size)
                node, slot = _tp_shard_cold_placement(rank, size)
                numa_map = str(node)
                # 같은 node의 다른 rank와 core가 겹치지 않게 시작 core를 민다 (kt worker_pool.cpp가 pool 생성
                # 시점에 읽는다). slot 0이면 0이라 rank 수 ≤ node 수인 기존 배치는 그대로다.
                os.environ["KT_CPU_CORE_OFFSET"] = str(slot * threads)
                logger.info("[prism] TP shard rank %d/%d: cold pool = %d threads on NUMA node %s "
                            "(cores %d-%d of the node)",
                            rank, size, threads, numa_map, slot * threads, slot * threads + threads - 1)
            # cold GPU 읽기가 켜져 있으면 slab을 이 device에 host-register한다.
            gpu_view_device = (
                torch.device(torch.cuda.current_device())
                if _cold_gpu_min_m() is not None else None
            )
            if numa_map:
                from kt_kernel import kt_kernel_ext

                nodes = [int(x) for x in numa_map.split(",")]
                cfg = kt_kernel_ext.WorkerPoolConfig()
                cfg.subpool_count = len(nodes)
                cfg.subpool_numa_map = nodes
                cfg.subpool_thread_count = [
                    threads // len(nodes) + (1 if i < threads % len(nodes) else 0)
                    for i in range(len(nodes))
                ]
                self._cold = KtColdBackend(
                    self.plan,
                    max_tokens=self.max_tokens,
                    num_numa_nodes=len(nodes),
                    cpuinfer=kt_kernel_ext.CPUInfer(cfg),
                    gpu_view_device=gpu_view_device,
                    hybrid_mask=bool(os.environ.get(_ENV_COLD_HYBRID_FRAC)),
                )
            else:
                self._cold = KtColdBackend(
                    self.plan,
                    max_tokens=self.max_tokens,
                    num_numa_nodes=numa_node_count(),
                    cpuinfer_threads=threads,
                    gpu_view_device=gpu_view_device,
                    hybrid_mask=bool(os.environ.get(_ENV_COLD_HYBRID_FRAC)),
                )
        return self._cold


_RUNTIME: Optional[_PrismRuntime] = None


def moe_tp_coords() -> tuple[int, int, int]:
    """(moe_tp_rank, moe_tp_size, moe_ep_size). 분산 초기화 전(단위 테스트·프로파일러)에는 (0, 1, 1)."""
    try:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        return int(p.moe_tp_rank), int(p.moe_tp_size), int(p.moe_ep_size)
    except Exception:
        return 0, 1, 1


def is_tp_owner() -> bool:
    """MoE-TP에서 routed expert를 실제로 가진 rank인가 (rank 0). TP=1이면 항상 True.

    TP 설계 (kt KTEPWrapperMethod와 같은 배치): expert 가중치·CPU 풀·GPU 티어는 **rank 0 하나**가
    전부 갖고(K-split은 TP shard가 아니라 whole row로), 나머지 rank는 0을 낸다 — 모델의 post-experts
    reduce(all-reduce / reduce-scatter)는 합이므로 결과가 같다. attention·shared expert·latent proj는
    평범한 TP로 GPU에 갈라진다. 이게 "GPU 2장에 dense, CPU에 expert"의 최소 형태다."""
    rank, size, _ = moe_tp_coords()
    return size == 1 or rank == 0 or tp_shard_coords() is not None


def tp_shard_coords() -> Optional[tuple[int, int]]:
    """MoE-TP shard가 켜져 있으면 (rank, size), 아니면 None. TP=1에서는 항상 None이다."""
    from sglang.srt.environ import envs

    rank, size, _ = moe_tp_coords()
    if size > 1 and envs.SGLANG_PRISM_TP_SHARD.get():
        return rank, size
    return None


def _get_runtime() -> _PrismRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        plan_path = os.environ[_ENV_PLAN]
        plan = parse_plan(plan_path)
        # sparsity plan이면 자산을 먼저 열어 shape까지 검증한다 (계약 ①):
        # 다른 모델의 calib을 적용하는 것은 dims 불일치와 같은 급의 silent
        # failure이므로 startup에서 죽는 편이 낫다. 비-owner rank는 자산을 열지 않는다
        # (executor를 만들지 않으므로 필요 없고, 382 MB를 rank마다 읽을 이유가 없다).
        calib = None
        if plan.sparsity is not None and is_tp_owner():
            from sglang.srt.layers.moe.prism.calib import CalibTables

            calib = CalibTables.load(plan.sparsity)
        validate_static(
            plan, calib_probe=None if calib is None else calib.probe()
        )
        logger.info(
            "[prism] plan loaded: %s (model_id=%s, sparsity=%s)",
            plan_path, plan.model_id,
            "none" if plan.sparsity is None else plan.sparsity.score,
        )
        shard = tp_shard_coords()
        inter_full = plan.dims.intermediate_size
        if shard is not None:
            # 이 rank의 plan·calib으로 바꾼다. 원본을 먼저 검증했으므로 여기서의 실패는 shard 조건
            # (블록 정렬, intermediate 배수) 위반뿐이다.
            from sglang.srt.layers.moe.prism import tp_shard
            from sglang.srt.layers.moe.prism.kernels import gpu_store_format

            block = gpu_store_format(plan.kernels.gpu_warm).tp_block
            if block <= 0:
                raise PlanError(
                    f"SGLANG_PRISM_TP_SHARD: gpu_warm kernel '{plan.kernels.gpu_warm}' store "
                    f"format does not support TP shard")
            rank, size = shard
            if calib is not None:
                calib = tp_shard.shard_calib(calib, inter_full, rank, size, block)
            plan = tp_shard.shard_plan(plan, rank, size, block)
            validate_static(plan, calib_probe=None if calib is None else calib.probe())
            logger.info("[prism] TP shard rank %d/%d: intermediate %d -> %d (block %d)",
                        rank, size, inter_full, plan.dims.intermediate_size, block)
        _RUNTIME = _PrismRuntime(plan, calib, tp_shard=shard, inter_full=inter_full)
    return _RUNTIME


class PrismMoEMethod(FusedMoEMethodBase):
    """FusedMoE의 quant_method 자리에 들어가는 Prism 실행기."""

    # loader.device_loading_context에게 "내 파라미터는 CPU가 제자리다"를 알린다 —
    # 없으면 로더가 CPU 파라미터를 offload로 오해해 층당 full weight를 GPU로 올렸다
    # 내리고 버린다 (계약 ③: full expert weight는 host 상주). 클래스 속성이라
    # __getattr__(gpu_method 위임)을 타지 않는다.
    keeps_params_on_host = True

    def __init__(self, gpu_method, layer_id: int):
        self.gpu_method = gpu_method  # create_moe_runner 등 미지 속성의 위임처
        self.layer_id = layer_id
        self._registered = False
        self._stream_future = None   # stream_note_loaded가 건 background 등록 (없으면 None)
        rank, size, ep = moe_tp_coords()
        if ep != 1:
            raise NotImplementedError(
                f"Prism does not support expert parallelism (moe_ep_size={ep}); use plain TP")
        self.tp_rank, self.tp_size = rank, size
        self.is_owner = is_tp_owner()
        # FusedMoE.weight_loader(fused_moe_triton/layer.py)의 prism hook이 읽는 모드:
        #   None   TP=1 — 평범한 로딩
        #   "full" owner — TP shard를 자르지 않고 whole row를 받는다
        #   "skip" 비-owner — 이 층의 routed expert 텐서를 버린다
        self.prism_tp_mode = None if size == 1 else ("full" if self.is_owner else "skip")

    def __getattr__(self, name):
        # __init__ 이전/자기 속성 미존재 시 재귀 방지 (kt의 알려진 함정)
        if name in ("gpu_method", "layer_id", "_registered", "tp_rank", "tp_size", "is_owner",
                    "prism_tp_mode", "_stream_future"):
            raise AttributeError(name)
        return getattr(self.gpu_method, name)

    def create_moe_runner(self, layer, moe_runner_config):
        # base 클래스에 실체(raise NotImplementedError)가 있어 __getattr__이
        # 안 잡는다 — 명시적 위임 (runner는 gpu_method 것이 생성되지만
        # apply를 우리가 전유하므로 사용되지 않음). 모델의 활성화(activation / swiglu_limit /
        # gemm1_alpha / gemm1_clamp_limit)는 여기서만 보이므로(MoeRunnerConfig) runtime에 적어
        # rejoin이 쓴다. 모르는 활성화는 from_runner_config가 즉사시킨다 — 조용히 silu로 계산하면
        # "돌아가는데 다른 모델"이 된다.
        act = Activation.from_runner_config(moe_runner_config)
        runtime = _get_runtime()
        if runtime.activation is None:
            logger.info("[prism] MoE activation = %s (rejoin#1에서 적용)", act)
            runtime.activation = act
        elif runtime.activation != act:
            raise PlanError(f"MoE activation differs across layers ({runtime.activation} vs {act})")
        rsf = getattr(moe_runner_config, "routed_scaling_factor", None)
        if rsf is not None:
            if runtime.routed_scaling_factor is not None and runtime.routed_scaling_factor != rsf:
                raise PlanError(
                    f"routed_scaling_factor differs across layers "
                    f"({runtime.routed_scaling_factor} vs {rsf})")
            if runtime.routed_scaling_factor is None:
                logger.info("[prism] routed_scaling_factor = %s (출력에 적용)", float(rsf))
            runtime.routed_scaling_factor = float(rsf)
        try:
            return self.gpu_method.create_moe_runner(layer, moe_runner_config)
        except Exception as exc:  # 내부 method의 runner는 쓰이지 않는다 — 실패해도 진행
            logger.warning("[prism] inner quant method create_moe_runner failed (ignored): %s", exc)
            return None

    # ── Stage 2 훅들 ─────────────────────────────────────────────────────
    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **extra_weight_attrs):
        from sglang.srt.utils import set_weight_attrs

        runtime = _get_runtime()
        dims = runtime.plan.dims
        # FusedMoE는 intermediate를 moe_tp_size로 갈라 넘긴다. prism의 expert는 TP shard가 아니라
        # whole row(inter_full)이고 owner rank에만 있다 (is_tp_owner 참조).
        inter_full = intermediate_size_per_partition * getattr(layer, "moe_tp_size", 1)
        if not self.is_owner:
            # 파라미터를 하나도 만들지 않는다: 모델 load_weights는 `name not in params_dict`로
            # expert 텐서를 건너뛰고(kimi_k3.py), 로더 hook은 prism_tp_mode="skip"으로 버리며,
            # apply는 0을 낸다. dummy 로더도 만질 파라미터가 없다.
            logger.info("[prism] layer %d: MoE-TP rank %d/%d holds no experts (owner = rank 0)",
                        self.layer_id, self.tp_rank, self.tp_size)
            return
        if (num_experts, hidden_size, inter_full) != (
            dims.num_experts, dims.hidden_size, runtime.inter_full
        ):
            raise PlanError(
                f"plan dims {(dims.num_experts, dims.hidden_size, runtime.inter_full)} "
                f"!= model dims {(num_experts, hidden_size, inter_full)} — "
                f"plan이 다른 모델에 적용되고 있음"
            )
        # full weight를 CPU에 — GPU에는 hot 스토어만 간다 (계약 ③). 파라미터의 이름/shape/
        # dtype/attrs는 포맷이 정한다 (bf16: sglang 기본 w13/w2; mxfp4: DeepSeekMxfp4MoEMethod와
        # 동일한 int8 nibble + fp32 BLOCK 배율 — 그 이름으로 로더가 채운다).
        # trap 방어 (weights.py docstring): gate-first w13 순서 가정 검증
        if getattr(self.gpu_method, "load_up_proj_weight_first", False):
            raise NotImplementedError("Prism assumes gate-first w13 ordering")
        # mxfp4 파라미터 명명은 감싸는 GPU method가 정한다 (formats.Mxfp4Format 참조):
        # DeepSeekMxfp4MoEMethod → *_weight_scale_inv fp32 / Mxfp4MoEMethod(K3, compressed-tensors)
        # → *_weight_scale u8. 로더는 이름으로 채우므로 여기서 어긋나면 배율이 조용히 1.0으로 남는다.
        from sglang.srt.layers.moe.prism.formats import Mxfp4Format

        layer._prism_mxfp4_naming = Mxfp4Format.naming_for_method(self.gpu_method)
        runtime.fmt.create_params(layer, num_experts, hidden_size, inter_full, params_dtype,
                                  extra_weight_attrs)

    def process_weights_after_loading(self, layer) -> None:
        fut = self._stream_future
        if fut is not None:
            # 읽는 도중에 이미 background 등록을 걸었다 — 끝나기를 기다리고(예외는 여기서 다시 난다) 끝.
            fut.result()
            return
        self._process_weights_now(layer)

    def _process_weights_now(self, layer, stream: bool = False) -> None:
        if not self.is_owner:
            self._registered = True   # 가진 것이 없다 — 등록할 것도 없다
            return
        if self._registered:
            return                    # 두 번 등록하지 않는다 (가중치는 이미 풀렸다)
        runtime = _get_runtime()
        # 파라미터는 CPU에 그대로 있다: `keeps_params_on_host`가 loader.py의
        # device_loading_context에게 왕복을 건너뛰게 한다. cold 주입은 C++가 host
        # memcpy로 읽으므로 CUDA 텐서의 data_ptr()를 넘기면 device 주소를
        # memcpy하다 segfault한다 (2026-08-20 스모크에서 실제 발생) — 그 왕복이
        # 있던 시절 take_full의 `_host()`가 방어선이었고, 지금은 왕복 자체가 없다.
        import time as _time
        # 로딩 훅만 torch 스레드를 되돌린다 (model_runner.load_model이 전역 1로 고정).
        # 원복은 finally에서 — 추론 경로는 다시 1스레드여야 한다 (kt가 자기 풀을 쓴다).
        # 겹쳐 등록(stream)할 때는 올리지 않는다: 읽는 thread와 등록 thread가 각자 104개짜리
        # OpenMP 팀을 굴리면 서로 헛돈다. 무거운 루프는 formats._expert_pool_map의 전용 pool이 맡는다.
        _threads_want = torch.get_num_threads() if stream else _load_threads()
        _threads_saved = torch.get_num_threads()
        if _threads_want != _threads_saved:
            torch.set_num_threads(_threads_want)
        try:
            self._register_layer(layer, runtime, _time)
        finally:
            if _threads_want != _threads_saved:
                torch.set_num_threads(_threads_saved)

    def _register_layer(self, layer, runtime, _time) -> None:
        from sglang.srt.layers.moe.prism.kernels import cold_pack_tile_rows
        from sglang.srt.layers.moe.prism.numa import gpu_numa_node
        from sglang.srt.layers.moe.prism.plan import Proj, Tier
        from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

        _t0 = _time.perf_counter()
        full = runtime.fmt.take_full(layer)
        if runtime.tp_shard is not None:
            # 이 rank의 intermediate 행만 남긴다. 그 뒤는 intermediate가 1/size인 평범한 layer다.
            full = runtime.fmt.tp_shard(full, runtime.inter_full, *runtime.tp_shard)
        _t1 = _time.perf_counter()
        # hot 밴드는 이 device에, warm pinned store는 그 GPU의 PCIe root와 같은
        # NUMA 노드에 상주한다 — 둘 다 로더의 입력이고 여기가 결정 지점이다
        # (계약 ③). 원격 소켓 warm은 UVA 읽기에 소켓 간 홉을 추가해 warm의
        # 존립 근거를 무너뜨리는데, 결과는 정확하고 느리기만 해서 어떤 테스트도
        # 잡지 못한다 — 그래서 로더가 배치 후 실제 노드를 검증하고 즉사한다.
        device = torch.device(torch.cuda.current_device())
        warm_kt = os.environ.get(_ENV_WARM_KT) == "1"
        prepared = prepare_layer_weights(
            self.layer_id, full.w13, full.w2, runtime.plan,
            calib=runtime.calib, device=device,
            warm_node=gpu_numa_node(device),
            # cold 스토어의 타일 올림 단위는 커널 키가 함의한다 (계약 ①).
            cold_tile_rows=cold_pack_tile_rows(runtime.plan.kernels.cpu_cold),
            warm_kt=warm_kt,
            fmt=runtime.fmt, w13_scale=full.w13_scale, w2_scale=full.w2_scale,
        )
        del full
        _t2 = _time.perf_counter()
        ep = runtime.plan.expert(self.layer_id, 0)
        if any(ep.proj(p).has_tier(Tier.COLD) for p in Proj):
            runtime.cold().load_layer(self.layer_id, prepared.cold, prepared.thr)
            prepared.cold = None  # 주입 완료 — 소유권은 C++ (계약 ③)
        _t3 = _time.perf_counter()
        if prepared.warm_kt is not None:
            runtime.cold().load_warm_layer(self.layer_id, prepared.warm_kt, prepared.thr,
                                           local_node=_hybrid_local_node(device))

        runtime.executor(device).register_layer(self.layer_id, prepared)

        # full 텐서 소멸 (계약 ③) — host RAM 회수
        runtime.fmt.release(layer)
        self._registered = True
        logger.info("[prism] layer %d registered (hot=%s cold=%s thr=%d) take_full %.1fs prepare %.1fs cold_load %.1fs register %.1fs",
                    self.layer_id, 
                    any(ep.proj(p).has_tier(Tier.HOT) for p in Proj),
                    any(ep.proj(p).has_tier(Tier.COLD) for p in Proj),
                    torch.get_num_threads(),
                    _t1 - _t0, _t2 - _t1, _t3 - _t2, _time.perf_counter() - _t3)

    # ── step-time ────────────────────────────────────────────────────────
    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk = dispatch_output.topk_output
        if not self.is_owner:
            # 비-owner rank의 몫은 0 — 모델의 post-experts reduce(합)가 owner의 결과를 전 rank에 퍼뜨린다.
            # (K3 `_forward_unfused`: experts → +shared → all_reduce; DSV2/GLM: 같은 자리의 all-reduce /
            # reduce-scatter. EP a2a 경로는 reduce를 생략하므로 지원하지 않는다 — __init__에서 즉사.)
            return StandardCombineInput(hidden_states=torch.zeros_like(x))
        runtime = _get_runtime()
        out = runtime.executor(x.device).run_layer(
            self.layer_id, x, topk.topk_ids, topk.topk_weights,
            activation=runtime.activation,
        )
        if runtime.activation is not None and runtime.activation.kind == "silu" \
                and runtime.activation.limit is not None:
            # DSV4 2604B 경로 체커: 모델이 "SwiGLU clamp를 적용하는 MoE 경로가 정확히 1회 돌았다"를
            # 층마다 단언한다 (deepseek_v4.py). prism은 clamp를 rejoin에서 적용하므로 같은 신호를 올린다.
            from sglang.srt.debug_utils.deepseek_v4_debug_utils import deepseek_v4_moe_code_path_checker

            deepseek_v4_moe_code_path_checker.observed += 1
        rsf = runtime.routed_scaling_factor
        if rsf is not None and rsf != 1.0:
            # **출력에** 곱한다 — 라우터 가중(topk_weights)에 곱하면 안 된다. 그 배열은 cold
            # 커널의 sparsity 정책이 `s = clip(p − λ(g_e − ḡ), 0, pmax)`로 읽는 입력이고,
            # calib은 `router_weight_norm: sum1`(합 1) 규약으로 만들어졌다. w32를 rsf배 하면
            # λ 항이 rsf배 세져 마스크가 조용히 달라진다. 수학적으로 동일한 두 위치가
            # sparsity 때문에 갈리는 지점이다.
            out = out * rsf
        return StandardCombineInput(hidden_states=out.to(x.dtype))


# ---------------------------------------------------------------------------
# 읽기와 등록 겹치기 (SGLANG_PRISM_STREAM_REGISTER=1)
# ---------------------------------------------------------------------------

_STREAM_STATE: dict = {}      # FusedMoE 모듈 경로 → {"module", "qm", "seen", "expected"} | False
_STREAM_POOL = None
_STREAM_FUTURES: list = []


def stream_register_enabled() -> bool:
    return bool(os.environ.get(_ENV_PLAN)) and os.environ.get(_ENV_STREAM_REGISTER) == "1"


def stream_note_loaded(model, param_name: str, expert_id, shard_id, params_dict) -> None:
    """모델 load_weights가 routed expert 텐서 하나를 파라미터에 쓴 직후 부른다.

    layer의 expert 파라미터가 **전부** 채워졌는지를 (파라미터, expert, shard) 집합의 크기로 판정한다:
    w13_*는 expert마다 gate/up 두 번, w2_*는 한 번 쓰이므로 기대값은 E × (2·#w13 파라미터 + #w2 파라미터)다.
    집합이라 중복 호출은 세지 않고, 하나라도 빠지면 영영 같아지지 않는다 — 그 layer는 기존 경로
    (전부 읽은 뒤 등록)로 남는다. 즉 판정 실패는 "겹치지 않음"으로만 떨어지고 가중치가 빠지지 않는다.
    """
    prefix, leaf = param_name.rsplit(".", 1)
    st = _STREAM_STATE.get(prefix)
    if st is None:
        st = False
        try:
            module = model.get_submodule(prefix)
        except AttributeError:
            module = None
        qm = getattr(module, "quant_method", None)
        if isinstance(qm, PrismMoEMethod) and qm.is_owner:
            E = _get_runtime().plan.dims.num_experts
            expected = 0
            for n in params_dict:
                if n.startswith(prefix + "."):
                    lf = n[len(prefix) + 1:]
                    if lf.startswith("w13_"):
                        expected += 2 * E
                    elif lf.startswith("w2_"):
                        expected += E
            st = {"module": module, "qm": qm, "seen": set(), "expected": expected}
        _STREAM_STATE[prefix] = st
    if st is False or st["seen"] is None:
        return
    st["seen"].add((leaf, int(expert_id), shard_id))
    qm = st["qm"]
    if len(st["seen"]) != st["expected"] or qm._stream_future is not None or qm._registered:
        return
    # 앞서 건 등록이 실패했으면 여기서 바로 터뜨린다 (끝까지 읽고 나서야 알게 되지 않도록).
    for f in _STREAM_FUTURES:
        if f.done():
            f.result()
    global _STREAM_POOL
    if _STREAM_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        # worker는 하나: 등록은 layer 순서대로, kt 주입도 직렬이다.
        _STREAM_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prism-stream-register")
    dev = torch.cuda.current_device() if torch.cuda.is_available() else None
    module = st["module"]

    def _job():
        if dev is not None:
            torch.cuda.set_device(dev)   # hot 스토어의 device는 호출 thread의 current device다
        qm._process_weights_now(module, stream=True)

    logger.info("[prism] layer %d: all %d expert tensors loaded — registering in background",
                qm.layer_id, st["expected"])
    qm._stream_future = _STREAM_POOL.submit(_job)
    _STREAM_FUTURES.append(qm._stream_future)
    st["seen"] = None   # 판정 끝 — 집합을 놓는다


# ---------------------------------------------------------------------------
# registry 등록 — env가 켜졌을 때만 predicate가 매치된다.
# priority 30: kt(20)보다 바깥 — 단 P0에서는 kt와 동시 사용을 상정하지 않음.
# ---------------------------------------------------------------------------

def _prism_predicate(layer, server_args):
    if not os.environ.get(_ENV_PLAN):
        return None
    return {"layer_id": layer.layer_id}


def _prism_factory(layer, gpu_method, ctx):
    return PrismMoEMethod(gpu_method, ctx["layer_id"])


from sglang.srt.layers.moe.quant_method_registry import register_moe_quant_wrapper

register_moe_quant_wrapper("prism", _prism_predicate, _prism_factory, priority=30)
