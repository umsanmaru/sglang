"""Online threshold controller: holds each (layer, proj)'s realized decode sparsity at its plan budget.

The calibrated threshold curves are fixed, but long contexts shrink activations, so a fixed
threshold cuts more than the budget p. Each layer gets one alpha per proj, shared by the GPU warm
masks and the kt cold masks. Both read live threshold tables (calib * alpha) through pointers that
are fixed at load, so rewriting the tables in place changes the next step's masks without touching
any kernel argument, including under CUDA-graph replay.

Per masked decode step the mask builders add {kept, total} mask units to counters (device for the
GPU tiers, pinned host for kt), and `step` launches one single-block kernel after the layer's rejoin.
Every `window` steps that kernel computes the realized full-K sparsity
d = (total - kept) / (window * top_k * K units), with hot rows counted as kept, sets
alpha <- clamp(alpha * (1 - mu * (d - p))), and rewrites both live tables from the calibrated copy.

With the turn re-plan (turn_replan.py)
--------------------------------------
Rows the re-plan promotes into its delta tier are hot rows: computed densely, never masked, and
counted exactly like the base hot rows, i.e. in neither ``kept`` nor ``total`` (the denominator is
full K either way).  So for the same inputs the controller sees the counts of a static plan in which
the promoted rows are hot.  With rows promoted it therefore sees fewer masked rows than without
re-plan and raises alpha on the remaining warm/cold rows to hold the budget p, as it would for a
plan with a larger hot tier.  If the promoted share is so large that the host (warm + cold) share
of K is below p, p is unreachable and alpha climbs to alpha_max (the same warning as
_warn_unreachable gives for a static hot tier); if a window has no host rows at all, alpha stays.

* A static tier still scans its promoted rows (NaN score: never kept) and counts them in its
  ``total`` -- unless it skips the expert entirely (warm dummy id, kt expert mask), then it counts
  nothing for it.  The re-planner keeps ``prom_units`` [3, E]: per expert, the mask units of its
  promoted rows that a static tier still scans.  The step kernel adds them for the routed experts
  to ``prom_ctr`` every step and uses total = GPU + kt total - prom_ctr.
* kt keeps a pair when ``max(e, 0) >= thr^2`` (NaN -> 0), so the re-planner needs kt's thresholds
  >= THR_FLOOR.  The floor is a property of the kt table, not of the calibration: ``host_floor``
  makes the kernel write the host table as max(calib * alpha, host_floor) on every rewrite (the
  device table, read by the GPU tiers whose compare is false for NaN, stays calib * alpha).
* Tables have one extra expert row E (a copy of row E-1): the warm decode tiers of the re-planner
  give a fully promoted expert the dummy id E, and its kernels read that row (no rows use it).

``ThresholdController.reset()`` returns every layer to its just-registered state between requests
(alpha = 1, live tables = calib with the host floor, counters, window position and log cleared); it is
part of PrismRuntime.reset_state (POST /prism/reset).
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
from typing import Mapping, Optional

import torch

from sglang.srt.layers.moe.prism.plan import PAIR_GROUP, Plan, Proj, Tier

logger = logging.getLogger(__name__)

# Row order of every [3, ...] controller buffer; kt's SparsityGeometry::keep_ctr uses the same order.
PROJ_ORDER = (Proj.GATE, Proj.UP, Proj.DOWN)
# Ring length of the per-window (alpha, d) log of each layer. Arbitrary; 1024 windows of 4096 tokens.
LOG_WINDOWS = 1024
# Seconds between report dumps while serving; arbitrary.
DUMP_INTERVAL_S = 30.0


class LayerThresholdState:
    """One layer's controller buffers. Every leading axis of size 3 follows PROJ_ORDER."""

    def __init__(self, calib_thr: Mapping[Proj, torch.Tensor], device: torch.device):
        calib = torch.stack([calib_thr[p].to(torch.float32) for p in PROJ_ORDER])
        self.num_experts = int(calib.shape[1])
        # Row E: the re-planner's dummy expert id (module docstring); a copy of row E-1.
        calib = torch.cat([calib, calib[:, -1:]], 1).contiguous()
        self.calib_dev = calib.to(device)  # [3, E + 1, ng], never written
        self.live_dev = self.calib_dev.clone()  # read by the GPU sparse tiers
        self.live_host = calib.pin_memory()  # read by kt; written by the step kernel through UVA
        self.gpu_ctr = torch.zeros(3, 2, dtype=torch.int64, device=device)
        self.cpu_ctr = torch.zeros(3, 2, dtype=torch.int64).pin_memory()
        # Turn re-plan (module docstring): scanned units of promoted rows, accumulated per step.
        self.prom_ctr = torch.zeros(3, dtype=torch.int64, device=device)
        self.prom_units: Optional[torch.Tensor] = None  # [3, E] int64 device, set by attach_replan
        self.host_floor = 0.0
        self._none_i64 = torch.empty(0, dtype=torch.int64, device=device)
        self.snap = torch.zeros(3, 2, dtype=torch.int64, device=device)
        self.tokens = torch.zeros(1, dtype=torch.int64, device=device)
        self.alpha = torch.ones(3, dtype=torch.float32, device=device)
        # Explicit dtype: the server sets torch's default dtype to the model's (bf16) during load.
        self.log = torch.full((LOG_WINDOWS, 3, 2), float("nan"), dtype=torch.float32).pin_memory()
        # Finished windows, published by the step kernel after their log entries.
        self.windows_host = torch.zeros(1, dtype=torch.int64).pin_memory()

    def host_tables(self) -> dict[Proj, torch.Tensor]:
        """Live [E, ng] tables for kt, in place of the calibrated curves (contiguous views)."""
        E = self.num_experts
        return {p: self.live_host[i, :E] for i, p in enumerate(PROJ_ORDER)}

    def device_table(self, proj: Proj) -> torch.Tensor:
        """Live [E, ng] device table (a view: same pointer as device_table_ext)."""
        return self.live_dev[PROJ_ORDER.index(proj), : self.num_experts]

    def device_table_ext(self, proj: Proj) -> torch.Tensor:
        """Live [E + 1, ng] device table: row E serves the re-planner's dummy expert id."""
        return self.live_dev[PROJ_ORDER.index(proj)]

    def gpu_counter(self, proj: Proj) -> torch.Tensor:
        return self.gpu_ctr[PROJ_ORDER.index(proj)]

    def attach_replan(self, host_floor: float) -> torch.Tensor:
        """The turn re-plan serves this layer: every host-table rewrite keeps kt's thresholds
        >= host_floor (also applied now), and the returned prom_units [3, E] (zeros; the
        re-planner writes it with every placement change) is taken off total per step."""
        if host_floor < 0:
            raise ValueError(f"thr_ctrl: host_floor must be >= 0, got {host_floor}")
        self.host_floor = float(host_floor)
        if host_floor > 0:
            self.live_host.clamp_(min=float(host_floor))
        if self.prom_units is None:
            self.prom_units = torch.zeros(3, self.num_experts, dtype=torch.int64,
                                          device=self.gpu_ctr.device)
        return self.prom_units


    @torch.no_grad()
    def reset(self) -> dict:
        """Back to the just-registered state (between requests; no step may run): alpha = 1, live tables
        rewritten from calib (the host table with host_floor, as attach_replan left it), every counter, the
        window position and the log cleared.  prom_units belongs to the re-planner (derived from its
        placement) and is left alone.  Returns what was cleared."""
        out = {"windows_done": int(self.windows_host[0]), "tokens": int(self.tokens.item()),
               "alpha": [round(float(a), 6) for a in self.alpha.tolist()]}
        self.live_dev.copy_(self.calib_dev)
        host = self.calib_dev.to("cpu", copy=True)
        if self.host_floor > 0:
            host.clamp_(min=self.host_floor)
        self.live_host.copy_(host)
        for t in (self.gpu_ctr, self.cpu_ctr, self.prom_ctr, self.snap, self.tokens,
                  self.windows_host):
            t.zero_()
        self.alpha.fill_(1.0)
        self.log.fill_(float("nan"))
        return out


class ThresholdController:
    """Owns every layer's LayerThresholdState and launches the per-step update."""

    def __init__(self, plan: Plan, *, log_path: Optional[str] = None):
        sparsity = plan.sparsity
        if sparsity is None or sparsity.controller is None:
            raise ValueError("ThresholdController needs plan.sparsity.controller")
        self._plan = plan
        self._ctrl = sparsity.controller
        rows_per_unit = PAIR_GROUP if sparsity.score == "k2wl2" else 1
        dims = plan.dims
        self._units_per_token = tuple(
            dims.top_k * dims.k_of(p) / rows_per_unit for p in PROJ_ORDER)
        self._layers: dict[int, LayerThresholdState] = {}
        if log_path:
            # The scheduler process may be killed without running atexit, so also dump periodically.
            atexit.register(self._dump, log_path)
            threading.Thread(target=self._dump_forever, args=(log_path,), daemon=True,
                             name="prism-thr-ctrl-dump").start()

    def register_layer(self, layer_idx: int, calib_thr: Mapping[Proj, torch.Tensor],
                       device: torch.device) -> LayerThresholdState:
        if layer_idx in self._layers:
            raise RuntimeError(f"thr_ctrl: layer {layer_idx} already registered")
        self._warn_unreachable(layer_idx)
        state = LayerThresholdState(calib_thr, device)
        self._layers[layer_idx] = state
        return state

    def layer(self, layer_idx: int) -> Optional[LayerThresholdState]:
        return self._layers.get(layer_idx)

    def step(self, layer_idx: int, topk_ids: Optional[torch.Tensor] = None) -> None:
        """One masked decode step of this layer; call it on the stream after the layer's rejoin.
        topk_ids (this step's routed experts) is required once the re-plan attached prom_units."""
        from sglang.kernels.ops.moe.prism.thr_ctrl import thr_ctrl_step

        s = self._layers[layer_idx]
        if s.prom_units is not None:
            if topk_ids is None:
                raise ValueError(f"thr_ctrl layer {layer_idx}: re-plan promoted units need topk_ids")
            prom, ids = s.prom_units, topk_ids.reshape(-1)
        else:
            prom, ids = s._none_i64, s._none_i64
        thr_ctrl_step(
            live_dev=s.live_dev, calib_dev=s.calib_dev, live_host=s.live_host,
            gpu_ctr=s.gpu_ctr, cpu_ctr=s.cpu_ctr, prom_ctr=s.prom_ctr,
            prom_units=prom, ids=ids, snap=s.snap, tokens=s.tokens,
            alpha=s.alpha, log=s.log, windows_host=s.windows_host,
            window=self._ctrl.window, mu=self._ctrl.mu,
            alpha_min=self._ctrl.alpha_min, alpha_max=self._ctrl.alpha_max,
            targets=self._targets(layer_idx), units_per_token=self._units_per_token,
            host_floor=s.host_floor,
        )

    def report(self) -> dict:
        """Per layer: the (alpha, sparsity) logged for each finished window, oldest first.

        Reads pinned host memory only, so it is safe from any thread while the server runs; a
        window appears once the step kernel that finished it has completed.
        """
        out = {}
        for idx, s in sorted(dict(self._layers).items()):
            done = int(s.windows_host[0])
            n = min(done, LOG_WINDOWS)
            windows = [s.log[(done - n + w) % LOG_WINDOWS].tolist() for w in range(n)]
            out[idx] = {
                "windows_done": done,
                "target": dict(zip((p.value for p in PROJ_ORDER), self._targets(idx))),
                "windows": [{p.value: {"alpha": w[i][0], "sparsity": w[i][1]}
                             for i, p in enumerate(PROJ_ORDER)} for w in windows],
            }
        return out

    def reset(self) -> dict:
        """Every layer back to its just-registered state (LayerThresholdState.reset); between requests, on
        the thread that launches the steps, with the device idle.  Returns a summary of what was cleared."""
        per = {idx: s.reset() for idx, s in sorted(dict(self._layers).items())}
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return {"layers": len(per),
                "windows_cleared": max((v["windows_done"] for v in per.values()), default=0),
                "tokens_cleared": max((v["tokens"] for v in per.values()), default=0)}

    def _targets(self, layer_idx: int) -> tuple[float, ...]:
        # Budgets are per layer and proj; kt and the GPU tiers both read expert 0 (cold_backend).
        ep = self._plan.expert(layer_idx, 0)
        return tuple(float(ep.proj(p).sparsity_p) for p in PROJ_ORDER)

    def _warn_unreachable(self, layer_idx: int) -> None:
        # Hot rows are never masked, so full-K sparsity cannot exceed the masked share of K.
        ep = self._plan.expert(layer_idx, 0)
        for p, target in zip(PROJ_ORDER, self._targets(layer_idx)):
            masked = 1.0 - ep.proj(p).rows(Tier.HOT) / self._plan.dims.k_of(p)
            if target > masked:
                logger.warning(
                    "[prism] thr_ctrl layer %d %s: budget p=%.3f exceeds the masked share %.3f "
                    "of K; alpha will saturate at alpha_max", layer_idx, p.value, target, masked)

    def _dump(self, path: str) -> None:
        try:
            tmp = f"{path}.tmp"
            with open(tmp, "w") as f:
                json.dump({"window": self._ctrl.window, "mu": self._ctrl.mu,
                           "alpha_range": [self._ctrl.alpha_min, self._ctrl.alpha_max],
                           "layers": self.report()}, f, indent=1)
            os.replace(tmp, path)
        except Exception as err:  # never let reporting take down serving or the exit path
            logger.warning("[prism] thr_ctrl report failed: %s", err)

    def _dump_forever(self, path: str) -> None:
        while True:
            time.sleep(DUMP_INTERVAL_S)
            self._dump(path)
