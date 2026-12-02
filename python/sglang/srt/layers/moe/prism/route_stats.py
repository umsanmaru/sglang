"""Decode routing recorder: which experts the router picks, per layer, at serving speed.

Why: the hot/warm/cold placement is planned from routing frequencies measured on a
calibration set. A served workload can route differently, and then the plan no longer
matches the work. This module measures the served routing inside the model, under CUDA
graphs, without slowing decode down.

What it records (all on the device, updated by graph-capturable ops only):

    route[L, E]          decode (layer, expert) selections of real rows, int64
    trace[cap, L, k]     the top-k ids of the last ``cap`` decode tokens (bs=1 rows only),
                         int16 ring buffer (off by default); lets offline analysis split the run by turn,
                         e.g. fit a placement on early turns and check it on later ones
    pos / written        ring cursor and number of trace rows written (device scalars)

Decode vs prefill: a call is *decode* when it runs on the CUDA-graph path (capture or
replay; sglang decode at bs <= cuda-graph-max-bs) or when it is an eager call with
``m <= eager_decode_max_m`` (default 1, for --disable-cuda-graph runs). Every other call is
an eager prefill call; the first MoE layer of each one **flushes** the device counters to
``out_path`` (one D2H + torch.save per prefill forward, i.e. once per turn). Graph replay does
not run Python, so prefill is the only place where host code sees the counters; to flush
after the last turn, send one more short request.

Batches: only real rows are counted. A decode batch is padded up to the next captured
CUDA-graph size (by default 1, 2, 4, 8, ...; three running requests replay the bs=4 graph
with one padded row). A padded row is left out in both forms it can take: ids the router
masked to -1, and rows at or past the non-padded bound that the caller passes as
``num_real`` (sglang's ``moe_num_token_non_padded`` static buffer, read on the device so the
captured graph follows it at replay). The counters are per server, not per request: with
several requests in a batch they hold the sum over all of them.

The first flush also **zeroes** the counters: what they hold then can only come from the
CUDA-graph capture warm-up (the server decodes nothing before its first prefill).

Output (.pt, torch.save): ``{"route": int64 [L, E], "route_prefill": int64 [L, E] (eager
prefill selections, cumulative), "time": float, "tokens": int, "trace": int16 [n, L, k]
(oldest first), "layers": [registered layer ids], "meta": {...}}``. ``route_analysis.py``
turns it into a planner sparsity DB / SURV file and reports per-tier coverage.

Enabled by ``SGLANG_PRISM_ROUTE_STATS=<path.pt>`` (``{n}`` in the path = one file per flush) (default off). The device cost per MoE layer
is one scatter_add_ (+ one index_copy_ when the trace is on) — a few µs per token in total.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class RouteRecorder:
    """Device-side routing counters for the prism executor (see module docstring)."""

    def __init__(self, num_layers: int, num_experts: int, top_k: int, device,
                 out_path: Optional[str], *, trace_tokens: int = 0,
                 eager_decode_max_m: int = 1, max_rows: int = 4096):
        if num_experts > torch.iinfo(torch.int16).max:
            raise ValueError("RouteRecorder trace stores expert ids as int16")
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.out_path = out_path
        self.eager_decode_max_m = int(eager_decode_max_m)
        self.device = torch.device(device)
        self.route = torch.zeros(num_layers, num_experts, dtype=torch.int64, device=self.device)
        # prefill (eager, non-decode) selections — counted after the flush of the same call,
        # so snapshot n holds the prefill of every chunk before the one that triggered it.
        self.route_prefill = torch.zeros(num_layers, num_experts, dtype=torch.int64,
                                         device=self.device)
        # Row indices for the padded-row mask: a fixed buffer, so the captured graph reads a
        # stable address. One entry per batch row (max_rows counts ids = rows * top_k).
        self._row_ids = torch.arange(max(1, -(-int(max_rows) // max(1, self.top_k))),
                                     dtype=torch.int64, device=self.device)
        self.trace_tokens = int(trace_tokens)
        if self.trace_tokens > 0:
            self.trace = torch.full((self.trace_tokens, num_layers, top_k), -1,
                                    dtype=torch.int16, device=self.device)
        else:
            self.trace = None
        self.pos = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.written = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._layers: set[int] = set()
        self._first_layer: Optional[int] = None
        self._last_layer: Optional[int] = None
        self._armed = False          # True after the first flush zeroed the warm-up counts
        self.flushes = 0
        self._t0 = time.time()

    # ── registration ─────────────────────────────────────────────────────
    def register_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(f"layer {layer_idx} outside [0, {self.num_layers})")
        self._layers.add(int(layer_idx))
        self._first_layer = min(self._layers)
        self._last_layer = max(self._layers)

    # ── hot path ─────────────────────────────────────────────────────────
    def is_decode(self, m: int, graph_flow: bool) -> bool:
        return bool(graph_flow) or m <= self.eager_decode_max_m

    def _real_mask(self, topk_ids: torch.Tensor, num_real: Optional[torch.Tensor]) -> torch.Tensor:
        """[M, k] bool: ids that belong to real rows (device ops only, graph-capturable)."""
        m = int(topk_ids.shape[0])
        real = topk_ids >= 0                              # rows the router masked to -1
        if num_real is not None and m > 1:                # rows at or past the non-padded bound
            if m > self._row_ids.numel():
                if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(f"RouteRecorder: batch of {m} rows exceeds the "
                                       f"{self._row_ids.numel()} rows it was sized for")
                self._row_ids = torch.arange(m, dtype=torch.int64, device=self.device)
            bound = num_real.reshape(-1)[:1].to(torch.int64)
            real = real & (self._row_ids[:m] < bound).unsqueeze(1)
        return real

    @torch.no_grad()
    def observe(self, layer_idx: int, topk_ids: torch.Tensor, *, graph_flow: bool,
                num_real: Optional[torch.Tensor] = None) -> None:
        """Called once per MoE layer call, before any tier runs.

        topk_ids [M, k] (device). num_real: device tensor holding the number of non-padded
        rows of this batch, or None when the batch has no padding."""
        m = int(topk_ids.shape[0])
        real = self._real_mask(topk_ids, num_real)
        idx = topk_ids.clamp_min(0).reshape(-1).to(torch.int64)
        src = real.reshape(-1).to(torch.int64)
        if not self.is_decode(m, graph_flow):
            if layer_idx == self._first_layer:
                self.flush()
            self.route_prefill[layer_idx].scatter_add_(0, idx, src)
            return
        self.route[layer_idx].scatter_add_(0, idx, src)
        if self.trace is not None and m == 1:
            self.trace[:, layer_idx].index_copy_(
                0, self.pos, topk_ids.reshape(1, -1)[:, : self.top_k].to(torch.int16))
            if layer_idx == self._last_layer:
                self.written.add_(1)
                self.pos.add_(1).remainder_(self.trace_tokens)

    # ── host side ────────────────────────────────────────────────────────
    @torch.no_grad()
    def reset(self) -> None:
        self.route.zero_()
        self.route_prefill.zero_()
        self.pos.zero_()
        self.written.zero_()
        if self.trace is not None:
            self.trace.fill_(-1)

    @torch.no_grad()
    def snapshot(self) -> dict:
        """Host copy of the counters (synchronizes the current stream)."""
        route = self.route.to("cpu")
        written = int(self.written.item())
        trace = None
        if self.trace is not None:
            t = self.trace.to("cpu")
            n = min(written, self.trace_tokens)
            if written > self.trace_tokens:
                p = int(self.pos.item())
                t = torch.cat([t[p:], t[:p]], dim=0)
            trace = t[:n].clone()
        layers = sorted(self._layers)
        # Every real decode row visits every registered layer once and adds top_k counts there.
        tokens = (int(route[layers[0]].sum()) // self.top_k) if layers else 0
        return {
            "route": route,
            "route_prefill": self.route_prefill.to("cpu"),
            "time": time.time(),
            "tokens": tokens,
            "trace": trace,
            "trace_written": written,
            "layers": layers,
            "meta": {
                "num_layers": self.num_layers, "num_experts": self.num_experts,
                "top_k": self.top_k, "trace_tokens": self.trace_tokens,
                "plan": os.environ.get("SGLANG_PRISM_PLAN"),
                "elapsed_s": round(time.time() - self._t0, 1),
                "flushes": self.flushes,
            },
        }

    def flush(self) -> None:
        """Called on eager prefill (first MoE layer). First call zeroes the warm-up counts."""
        try:
            if not self._armed:
                self.reset()
                self._armed = True
                logger.info("[prism] route_stats armed (capture warm-up counts dropped) -> %s",
                            self.out_path)
                return
            self.flushes += 1
            snap = self.snapshot()
            if self.out_path:
                # "{n}" in the path keeps one cumulative snapshot per flush (per-turn analysis)
                path = self.out_path.replace("{n}", f"{self.flushes:05d}")
                tmp = path + ".tmp"
                torch.save(snap, tmp)
                os.replace(tmp, path)
            logger.info("[prism] route_stats flush #%d: %d decode tokens, %d trace rows",
                        self.flushes, snap["tokens"], 0 if snap["trace"] is None
                        else snap["trace"].shape[0])
        except Exception:  # a measurement fault must not take the server down
            logger.exception("[prism] route_stats flush failed")
