"""Lazy Prism runtime ownership, independent of SGLang lifecycle integration.

The integration owns the process singleton and supplies live configuration and
capture callbacks. This context owns resources, backend and executor; layers
borrow them. Failed initialization retains the same partial-resource/retry
behavior as the legacy implementation. No new cleanup or caching policy.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from sglang.srt.layers.moe.prism.activation import Activation
from sglang.srt.layers.moe.prism.plan import Plan, Proj, Tier
from sglang.srt.layers.moe.prism.runtime.config import PrismEnvConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuntimeBindings:
    """Resolve integration inputs at their original lazy read boundaries."""

    config: Callable[[], PrismEnvConfig]
    cold_gpu_min_m: Callable
    warm_kt_enabled: Callable
    hybrid_local_node: Callable
    capture_mode_fn: Callable[[], Callable[[], bool]]


class PrismRuntime:
    """프로세스 전역 1벌: plan + resources + cold backend + executor.

    (kt의 SharedStagingBuffer/SharedFullContext와 같은 배치 — apply는
    per-layer 호출이라 cross-layer 상태를 전역이 들어야 한다)
    """

    def __init__(self, plan: Plan, calib=None, *, bindings: RuntimeBindings):
        self._bindings = bindings
        from sglang.srt.layers.moe.prism.kernels import gpu_store_format

        self.plan = plan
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
        self.has_warm = any(
            plan.expert(l, e).proj(p).has_tier(Tier.WARM)
            for (l, e) in plan.experts for p in Proj
        )
        if self.has_cold:
            # 스토어 포맷과 cold 커널의 호환 (mxfp4 ↔ kt_amx_fp4 / bf16 ↔ kt_*_bf16) — startup에서 즉사.
            self.fmt.check_cold_kernel(plan.kernels.cpu_cold)
        # sparsity 점수·threshold 테이블 (dense plan이면 None). 프로세스에 1벌 —
        # 레이어마다 다시 열면 382MB 자산을 40번 읽게 된다.
        self.calib = calib
        # Online threshold controller (thr_ctrl.py); None keeps the calibrated tables fixed.
        self.thr_ctrl = None
        if plan.sparsity is not None and plan.sparsity.controller is not None:
            from sglang.srt.layers.moe.prism.thr_ctrl import ThresholdController

            self.thr_ctrl = ThresholdController(
                plan, log_path=self._bindings.config().thr_ctrl_log_path)
        self.max_tokens = self._bindings.config().max_tokens
        self._resources = None
        self._cold = None
        self._executor = None
        self._flag_monitor = None
        # which CPU-expert dispatch graph decode uses: "flag_sync" | "host_nodes" | "none" (no kt);
        # None until the executor is built. Recorded for benchmarks (flag_sync_setup.py).
        self.cold_dispatch: Optional[str] = None
        self.flag_sync_fallback_reason: Optional[str] = None
        self._pool = None
        self._pool_checked = False
        self._route_stats = None

    def _warn_unbuilt_kernels(self) -> None:
        """Plan pre-check, warn only: kernel entries this plan can reach that are not built."""
        from sglang.srt.layers.prism.kernels import unsupported_plan_kernels

        sparsity = self.plan.sparsity
        required, optional = unsupported_plan_kernels(
            self.plan.kernels.gpu_warm,
            moe=True,
            has_warm=self.has_warm,
            sparse_score=None if sparsity is None else sparsity.score,
            cold_on_gpu=self.has_cold and self._bindings.cold_gpu_min_m() is not None,
        )
        for msg in required:
            logger.warning("[prism] plan can reach an unbuilt kernel entry; %s", msg)
        for msg in optional:
            logger.info("[prism] no fused entry, two launches instead; %s", msg)

    def executor(self, device: torch.device):
        if self._executor is None:
            import os as _os

            from sglang.srt.layers.moe.prism.keepalive import start_keepalive

            # env-gated (default off): spinners on the hyperthread siblings of the server CPUs keep the
            # CUDA host-node callback thread out of deep C-states (keepalive.py)
            start_keepalive(_os.environ.get("SGLANG_PRISM_KEEPALIVE_CPUS"))
            from sglang.srt.layers.moe.prism.executor import PrismExecutor
            from sglang.srt.layers.moe.prism.kernels import resolve_gpu_kernel
            from sglang.srt.layers.moe.prism.resources import (
                ExecutionResources,
                ResourceSpec,
            )

            resolve_gpu_kernel(self.plan.kernels.gpu_warm)  # 이름 검증
            self._warn_unbuilt_kernels()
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
            gmin = self._bindings.config().grouped_min_m_raw
            mask_stats = None
            if self._bindings.config().mask_stats_path:
                from sglang.srt.layers.moe.prism.mask_stats import MaskStats

                mask_stats = MaskStats(self.plan, self.calib, self._bindings.config().mask_stats_path,
                                       every=self._bindings.config().mask_stats_every,
                                       nan_probe=self._bindings.config().mask_stats_nan_probe,
                                       thr_ctrl=self.thr_ctrl,
                                       surv_path=self._bindings.config().mask_stats_surv_path)
            pool = self.expert_pool(device)
            replan = self.turn_replan(device)
            route_stats = None
            if self._bindings.config().route_stats_path or (pool is not None and pool.replan) \
                    or replan is not None:
                from sglang.srt.layers.moe.prism.route_stats import RouteRecorder

                d = self.plan.dims
                route_stats = RouteRecorder(
                    d.num_layers, d.num_experts, d.top_k, device,
                    self._bindings.config().route_stats_path,
                    trace_tokens=self._bindings.config().route_stats_trace,
                    max_rows=max(self.max_tokens, 1) * d.top_k)
            if replan is not None:
                replan.recorder = route_stats
                from sglang.srt.layers.moe.prism.turn_replan import install_decode_hook as _rp_hook

                _rp_hook(replan)        # raises if the decode pre-replay callback cannot be registered
            if pool is not None:
                pool.recorder = route_stats
                if pool.replan:
                    from sglang.srt.layers.moe.prism.expert_pool import install_decode_hook

                    install_decode_hook(pool)
            cold = self.cold() if (self.has_cold or
                                   (self.has_warm and self._bindings.warm_kt_enabled(self.fmt))) else None
            cfg = self._bindings.config()
            flag_sync = False
            if cfg.flag_sync and cold is not None:
                if cold.flag_sync_on:           # started by an earlier, failed executor init
                    flag_sync = True
                else:
                    # env-gated (default off): graph decode joins kt through stream memops and a pinned
                    # busy-polling coordinator instead of host nodes (kt cpu_backend/flag_sync.h). A
                    # start-up probe decides; on failure: one warning, host-node path (flag_sync_setup.py)
                    from sglang.srt.layers.moe.prism.runtime.flag_sync_setup import setup_flag_sync

                    st = setup_flag_sync(cold, cfg, device, log=logger)
                    flag_sync = st.dispatch == "flag_sync"
                    self._flag_monitor = st.monitor
                    self.flag_sync_fallback_reason = st.reason or None
            self.cold_dispatch = ("flag_sync" if flag_sync else "host_nodes") if cold is not None else "none"
            logger.info("[prism] cold dispatch: %s", self.cold_dispatch)
            self._executor = PrismExecutor(
                self.plan, self._resources,
                cold,
                cold_stream=self._bindings.config().cold_stream,
                capture_mode_fn=self._bindings.capture_mode_fn(),
                grouped_min_m=self._bindings.config().parse_grouped_min_m(gmin),
                split_streams=self._bindings.config().split_streams,
                cold_gpu_min_m=self._bindings.cold_gpu_min_m(),
                cold_hybrid_frac=self._bindings.config().cold_hybrid_frac,
                # plan shard 인덱스 중 GPU-local NUMA 노드: NUMA_MAP이 있으면 그 리스트에서 찾고,
                # 없으면 shard 인덱스 = 물리 노드.
                hybrid_local_node=self._bindings.hybrid_local_node(device),
                warm_cpu_min_m=self._bindings.config().warm_cpu_min_m,
                warm_cpu_max_m=self._bindings.config().warm_cpu_max_m(self.fmt.name, PrismExecutor.COLD_GPU_MIN_M),
                cold_async=self._bindings.config().cold_async,
                cold_split=self._bindings.config().cold_split,
                flag_sync=flag_sync,
                mask_stats=mask_stats,
                thr_ctrl=self.thr_ctrl,
                route_stats=route_stats,
                expert_pool=pool,
                turn_replan=replan,
            )
        return self._executor

    def turn_replan(self, device):
        """The per-turn row-level re-planner (turn_replan.py) or None (SGLANG_PRISM_REPLAN_GB unset)."""
        cfg = self._bindings.config()
        if cfg.replan_gb <= 0:
            return None
        if getattr(self, "_replan", None) is None:
            from sglang.srt.layers.moe.prism.turn_replan import TurnReplanner

            if self.fmt.name != "mxfp4":
                raise NotImplementedError("turn re-plan supports the mxfp4 store only")
            if cfg.pool_gb > 0:
                raise ValueError("SGLANG_PRISM_REPLAN_GB and SGLANG_PRISM_POOL_GB are exclusive")
            if not cfg.replan_asset or not cfg.replan_ckpt:
                raise ValueError("SGLANG_PRISM_REPLAN_GB needs SGLANG_PRISM_REPLAN_ASSET and _CKPT")
            d = self.plan.dims
            self._replan = TurnReplanner(
                cfg.replan_asset, cfg.replan_ckpt, device, budget_bytes=cfg.replan_gb * 2 ** 30,
                num_layers=d.num_layers, num_experts=d.num_experts, top_k=d.top_k,
                hidden=d.hidden_size, inter=d.intermediate_size, n0=cfg.replan_prior_tokens,
                log_path=cfg.replan_log, fmt=self.fmt, enabled=True, settings=cfg.replan_settings())
            self._replan.turn_enabled = cfg.replan_turn
            self._replan.max_jobs = cfg.replan_max_jobs
            self._replan.dump_path = cfg.replan_dump
            if self.has_cold:
                self.cold().keep_replan_index = True
        return self._replan

    def replan_status(self) -> Optional[dict]:
        """TurnReplanner.status() (enabled / disabled reason, load-time fill, job counts, last error), or None
        when the turn re-plan is off or not built yet."""
        rp = getattr(self, "_replan", None)
        return None if rp is None else rp.status()

    def expert_pool(self, device):
        """The VRAM expert pool (expert_pool.py) or None. Built once, before the first layer's
        full weights are released (method._register_layer fills it per layer)."""
        cfg = self._bindings.config()
        if cfg.pool_gb <= 0:
            return None
        if self._pool is None:
            from sglang.srt.layers.moe.prism.expert_pool import (
                CheckpointReader, ExpertPool, load_asset,
            )

            if self.fmt.name != "mxfp4":
                raise NotImplementedError("expert pool supports the mxfp4 store only")
            if not cfg.pool_asset:
                raise ValueError("SGLANG_PRISM_POOL_GB needs SGLANG_PRISM_POOL_ASSET")
            d = self.plan.dims
            prior, live = load_asset(cfg.pool_asset)
            slots = ExpertPool.slots_for_bytes(d.hidden_size, d.intermediate_size, cfg.pool_gb * 1e9)
            reader = CheckpointReader(cfg.pool_ckpt) if cfg.pool_ckpt else None
            self._pool = ExpertPool(
                d.num_layers, d.num_experts, d.top_k, d.hidden_size, d.intermediate_size,
                slots, device, prior=prior, live_bytes=live, n0=cfg.pool_prior_tokens,
                staging_slots=cfg.pool_staging_slots, reader=reader,
                replan=cfg.pool_replan and reader is not None, log_path=cfg.pool_log, fmt=self.fmt)
            self._pool.build_tiers()
            logger.info("[prism] expert pool: %d slots (%.2f GB), replan=%s, ckpt=%s",
                        slots, slots * self._pool.geo.slot_bytes() / 1e9, self._pool.replan,
                        cfg.pool_ckpt)
        return self._pool

    def fill_expert_pool(self, layer_idx: int, full, device) -> None:
        """Load-time fill of a layer's initial (wiki-prior) experts from the full weights; the
        first fill is cross-checked against the checkpoint reader the migration will use."""
        pool = self.expert_pool(device)
        if pool is None:
            return
        import torch as _t

        from sglang.srt.layers.moe.prism.expert_pool import expert_from_full

        inter = self.plan.dims.intermediate_size
        n = pool.fill_layer(layer_idx, lambda e: expert_from_full(full, inter, e))
        if not self._pool_checked and pool.reader is not None:
            e0 = pool.initial_layer_experts(layer_idx)[:1] or [0]
            a = expert_from_full(full, inter, e0[0])
            b = pool.reader.expert(layer_idx, e0[0])
            for p in a:
                if not (_t.equal(a[p][0], b[p][0]) and _t.equal(a[p][1], b[p][1])):
                    raise RuntimeError(f"expert pool: checkpoint reader disagrees with the loader "
                                       f"for layer {layer_idx} expert {e0[0]} {p}")
            self._pool_checked = True
            logger.info("[prism] expert pool: checkpoint reader matches the loader (L%d e%d)",
                        layer_idx, e0[0])
        logger.info("[prism] expert pool: layer %d filled %d experts", layer_idx, n)

    def cold(self):
        if self._cold is None:
            from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
            from sglang.srt.layers.moe.prism.numa import numa_node_count

            # 기본값 = 물리 코어 − 2 (HT 제외, 메인/tokenizer 여유).
            # 과다구독은 submit/sync 고정비를 폭증시킨다 (실측 2026-08-20:
            # 물리 16코어에 60스레드 → sync 회당 1.85ms, 14스레드 → 0.05ms).
            threads = self._bindings.config().cpuinfer_threads
            numa_map = self._bindings.config().numa_map_raw
            # cold GPU 읽기가 켜져 있으면 slab을 이 device에 host-register한다.
            gpu_view_device = (
                torch.device(torch.cuda.current_device())
                if self._bindings.cold_gpu_min_m() is not None else None
            )
            if numa_map:
                from kt_kernel import kt_kernel_ext

                nodes = self._bindings.config().parse_numa_map(numa_map)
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
                    hybrid_mask=self._bindings.config().hybrid_mask,
                )
            else:
                self._cold = KtColdBackend(
                    self.plan,
                    max_tokens=self.max_tokens,
                    num_numa_nodes=numa_node_count(),
                    cpuinfer_threads=threads,
                    gpu_view_device=gpu_view_device,
                    hybrid_mask=self._bindings.config().hybrid_mask,
                )
        return self._cold

