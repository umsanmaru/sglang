"""Per-turn row-level re-plan of the hot tier (decode only). Env-gated, default off.

What it is
----------
The static plan's tiers stay as loaded (every row of every expert lives in exactly one of hot / warm /
cold, so prefill is unchanged).  On top of it, a fixed VRAM budget holds a **delta tier**: 32-row blocks
of any (layer, expert, proj), in the GPU store format, run by the same dense worklist GEMV as the hot
tier.  At every turn boundary the placement is re-solved with **Jun's v4 objective** on the session's
routing so far (wiki prior worth ``n0`` tokens + past decode + prefill so far, causal): the per-region
Pareto sets dumped from the planner are re-weighted by f_new / f_wiki (region cost = per-call cost x
routing frequency) and the Lagrangian pick is redone (no re-enumeration).  The rows that the new plan
wants hot but the base plan keeps in warm or cold are the delta tier's content; only the diff moves.

This is not an expert cache: the unit is a 32-row block of one projection, chosen by the planner's
cost model (which also decides the GPU-path vs CPU-path balance of every region), and the set is
re-planned once per turn, never on a miss.

Nothing is computed twice (decode, M == 1)
------------------------------------------
A promoted block's rows are skipped by their static tier through the k2wl2 pair mask: their score
weights (``a = wn^2``) are set to NaN in the live tables that the warm GPU kernel (``SparseSpec.a``,
device) and the kt cold kernel (``_sparsity_tables[*_wn_sq]``, host, read through a raw pointer every
step) consume.  The GPU keeps a NaN energy as NaN and its ordered ``>= thr^2`` is false at any
threshold.  kt clamps the energy first (``max(e, 0)``, NaN -> 0), so a poisoned pair has energy 0 and
is skipped only if thr > 0: at load the kt threshold curves get a floor THR_FLOOR (zero entries: the
dense hash layers 0-2, and slots whose budget clips to s = 0).  test_turn_replan_gpu.py checks all of
it (thresholds 0 / mid / inf, prefill, graph replay, and a no-poison negative control).  That is the row-level skip in kt:
no kt code change, no extra kernel argument.  Masks exist only at M == 1, which is also the only time
the delta tier runs; prefill (M > 1, dense masks off) computes promoted rows in their static tier.

Migration
---------
The job (solve + diff + read of the added blocks from the checkpoint into pinned staging) runs on a CPU
thread, started at the end of a prefill forward (the turn's prefill).  It is applied by a hook before a
decode CUDA-graph replay (never during prefill): stream sync, H2D of the added blocks, per-layer
compaction of the delta arena (device-to-device), row_off / k_index rewrite, table poison / restore.
All device buffers keep their addresses, so captured graphs stay valid.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

PROJS = ("gate", "up", "down")
BLK = 32
CODE_ROWS = BLK // 2      # mxfp4 codes rows per block (two k per byte row)
THR_FLOOR = 1e-18         # kt threshold floor (see register_layer)


# ── solver (Jun's v4 objective, incremental) ─────────────────────────────────
class IncSolver:
    """Vectorized re-solve over the dumped v4 Pareto sets.  lat_c(f) = lat_c * f / f_wiki."""

    def __init__(self, asset):
        a = asset
        self.lat = a["lat"].astype(np.float64)
        self.pers = a["pers"].astype(np.float64)
        self.reg = a["reg"].astype(np.int64)
        self.hh = a["hh"].astype(np.int64)
        self.R = int(self.reg.max()) + 1
        self.rl = a["r_layer"].astype(np.int64)
        self.re = a["r_expert"].astype(np.int64)
        self.rp = a["r_proj"].astype(np.int64)
        self.f_old = a["f_old"].astype(np.float64)
        self.budget = float(a["budget"]) - float(a["pinned"])
        self.start = np.searchsorted(self.reg, np.arange(self.R))
        # Promoted rows stay in their static tier, masked (NaN score) but still scanned, unless the whole
        # region is hot -- then the expert leaves the warm/cold path (dummy id / kt expert mask).  Measured
        # (fixedcost bench): masked rows keep ~2 ns per dense KB.  Charge it per config so that 90% -> 100%
        # hot is worth what it saves: lat += f_wiki * SCAN * bytes(promoted rows), zero for an all-hot config.
        self.hh_base = None
        self.scan_ns_per_kb = float(__import__("os").environ.get("SGLANG_PRISM_REPLAN_SCAN_NS_PER_KB", "2.0"))

    def set_base(self, base_hot_rows: np.ndarray, kdim: np.ndarray, ncols: np.ndarray):
        """base_hot_rows [R], kdim [R] (K of the region), ncols [R]: adds the scan term to every config."""
        self.hh_base = base_hot_rows
        prom = np.maximum(self.hh - base_hot_rows[self.reg], 0)
        full = self.hh >= kdim[self.reg]
        kb = prom * ncols[self.reg] * 0.53125 / 1024.0
        f = self.f_old[self.rl, self.re][self.reg]
        self.lat = self.lat + np.where(full, 0.0, f * self.scan_ns_per_kb * kb)
        assert np.all(np.diff(self.reg) >= 0)

    def _pick(self, lat, lam):
        score = lat + lam * self.pers
        mn = np.minimum.reduceat(score, self.start)
        hit = np.nonzero(score <= mn[self.reg] * (1 + 1e-12) + 1e-9)[0]
        order = np.lexsort((self.pers[hit], self.reg[hit]))
        c = hit[order]
        first = np.ones(c.size, bool)
        first[1:] = self.reg[c][1:] != self.reg[c][:-1]
        idx = np.full(self.R, -1, np.int64)
        idx[self.reg[c[first]]] = c[first]
        return idx

    def solve(self, f_new: np.ndarray, f_floor: float = 3.052e-05, iters: int = 50):
        s = np.maximum(f_new[self.rl, self.re], f_floor) / self.f_old[self.rl, self.re]
        lat = self.lat * s[self.reg]
        lo, hi = 0.0, 1.0
        while self.pers[self._pick(lat, hi)].sum() > self.budget:
            hi *= 4
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if self.pers[self._pick(lat, mid)].sum() > self.budget:
                lo = mid
            else:
                hi = mid
        idx = self._pick(lat, hi)
        return idx, float(lat[idx].sum())

    def hot_rows(self, idx) -> np.ndarray:
        """[L, E, 3] hot rows of the solution."""
        L, E = self.f_old.shape
        out = np.zeros((L, E, 3), np.int64)
        out[self.rl, self.re, self.rp] = self.hh[idx]
        return out


def estimate_freq(prior, n0, decode_counts, d_tok, prefill_counts, p_tok, top_k, w_prefill=1.0):
    """Session routing frequency (sum = top_k per layer): wiki prior worth n0 tokens + decode + prefill."""
    num = prior * n0 + decode_counts + w_prefill * prefill_counts
    den = n0 + d_tok + w_prefill * p_tok
    f = num / max(den, 1e-9)
    s = f.sum(1, keepdims=True)
    return f / np.maximum(s, 1e-12) * top_k


# ── checkpoint blocks ────────────────────────────────────────────────────────
class BlockReader:
    """32-row blocks of one routed expert projection, in the GPU store orientation.

    Reads straight from the safetensors files through mmap + torch.frombuffer and slices only the block
    columns, so the copy (and the page faults behind it) run inside torch ops that release the GIL --
    a staging thread must not stall the scheduler thread (safetensors.get_tensor reads the whole tensor
    and holds the GIL; on a cold page cache that cost ~40 s of TTFT on the first turn)."""

    def __init__(self, ckpt_dir: str):
        import mmap
        import os
        import struct

        from sglang.srt.layers.moe.prism.checkpoint_reader import CheckpointReader

        self.r = CheckpointReader(ckpt_dir)            # name format + weight map
        self._mm, self._hdr = {}, {}
        self._mmap, self._struct, self._os = mmap, struct, os

    def _tensor(self, name):
        fn = self.r.weight_map[name]
        if fn not in self._mm:
            path = self._os.path.join(self.r.dir, fn)
            with open(path, "rb") as fh:
                n = self._struct.unpack("<Q", fh.read(8))[0]
                self._hdr[fn] = (8 + n, json.loads(fh.read(n)))
                self._mm[fn] = self._mmap.mmap(fh.fileno(), 0, access=self._mmap.ACCESS_READ)
        base, hdr = self._hdr[fn]
        meta = hdr[name]
        a, b = meta["data_offsets"]
        return meta, base + a, b - a

    def _raw(self, name):
        meta, off, n = self._tensor(name)
        buf = torch.frombuffer(self._mm[self.r.weight_map[name]], dtype=torch.uint8, count=n, offset=off)
        return meta, buf

    def blocks(self, layer: int, e: int, p: str, blks) -> tuple:
        from sglang.srt.layers.moe.prism.checkpoint_reader import _CKPT_W, e8m0_bytes

        nf = self.r.name_fmt
        wn = nf.format(l=layer, e=e, w=_CKPT_W[p], kind="weight")
        sn = nf.format(l=layer, e=e, w=_CKPT_W[p], kind="scale")
        wm, wb = self._raw(wn)                          # codes [N, K/2] (int8/uint8, 1 B)
        N, K2 = wm["shape"]
        codes = wb.view(N, K2)
        sm, sb = self._raw(sn)
        Ns, K32 = sm["shape"]
        if sm["dtype"] in ("F8_E8M0", "U8", "I8"):
            scales = sb.view(Ns, K32)
        else:                                           # fp32 powers of two (older exports)
            scales = e8m0_bytes(sb.view(torch.float32).view(Ns, K32))
        b = torch.as_tensor(np.asarray(blks, np.int64))
        # store orientation: codes [K/2, N] -> block rows [16 b, 16 b + 16); scales [K/32, N] -> row b
        cols = (b[:, None] * CODE_ROWS + torch.arange(CODE_ROWS)[None]).reshape(-1)
        c = codes.index_select(1, cols).t().contiguous().view(len(blks), CODE_ROWS, N)
        sc = scales.index_select(1, b).t().contiguous().view(len(blks), 1, Ns)
        return c, sc


# ── per-layer state ──────────────────────────────────────────────────────────
@dataclass
class _ProjArena:
    cap: int                       # blocks
    n: int                         # columns
    codes: torch.Tensor            # u8 [cap*16, N] device
    scales: torch.Tensor           # u8 [cap, N] device
    row_off: torch.Tensor          # i32 [E+1] device
    k_index: torch.Tensor          # u16 [cap*32] device
    content: list = field(default_factory=list)   # [(e, blk)] in store order


@dataclass
class _LayerHandles:
    """Where a block's rows sit in the static tiers, and the live score tables to poison."""
    warm_spec_a: dict              # proj -> device fp32 a table (warm store order) or None
    warm_index: dict               # proj -> (row_off np [E+1], k_index np) or None
    cold_table: dict               # proj -> host fp32 wn_sq table (kt padded store order) or None
    cold_index: dict               # proj -> (row_off np [E+1], k_index np) or None


@dataclass
class Job:
    seq: int
    t_start: float
    tokens: int = 0
    adds: dict = field(default_factory=dict)       # (l, p) -> [(e, blk, staging_idx)]
    removes: dict = field(default_factory=dict)    # (l, p) -> [(e, blk)]
    target: dict = field(default_factory=dict)     # (l, p) -> sorted [(e, blk)]
    staged: dict = field(default_factory=dict)     # p -> (codes pinned [n,16,N], scales pinned [n,1,N])
    solve_s: float = 0.0
    n_from_warm: int = 0
    pending_bytes: int = 0
    stage_s: float = 0.0
    pred_lat_us: float = 0.0
    error: Optional[str] = None
    done: threading.Event = field(default_factory=threading.Event)


class TurnReplanner:
    def __init__(self, asset_path: str, ckpt_dir: str, device, *, budget_bytes: float,
                 num_layers: int, num_experts: int, top_k: int, hidden: int, inter: int,
                 n0: float = 512.0, log_path: Optional[str] = None, fmt=None, enabled: bool = True,
                 max_stage_blocks: int = 40000):
        a = dict(np.load(asset_path))
        La = a["f_old"].shape[0]
        if num_layers < La:      # truncated model: keep layers [0, num_layers), scale the expert budget
            keep_r = a["r_layer"] < num_layers
            keep_c = keep_r[a["reg"]]
            remap = np.cumsum(keep_r) - 1
            for k in ("lat", "pers", "hh", "hw"):
                a[k] = a[k][keep_c]
            a["reg"] = remap[a["reg"][keep_c]].astype(np.int32)
            for k in ("r_layer", "r_expert", "r_proj"):
                a[k] = a[k][keep_r]
            frac = num_layers / La
            a["budget"] = np.array((float(a["budget"]) - float(a["pinned"])) * frac)
            a["pinned"] = np.array(0.0)
            for k in list(a):
                if k == "f_old" or k.startswith(("order_", "qblk_", "tier_")):
                    a[k] = a[k][:num_layers]
        self.asset = a
        self.L, self.E, self.top_k = num_layers, num_experts, top_k
        self.K = {"gate": hidden, "up": hidden, "down": inter}
        self.N = {"gate": inter, "up": inter, "down": hidden}
        self.order = {p: a[f"order_{p}"] for p in PROJS}
        self.qblk = {p: a[f"qblk_{p}"].astype(np.float32) for p in PROJS}
        self.base_tier = {p: a[f"tier_{p}"] for p in PROJS}
        self.prior = a["f_old"] / a["f_old"].sum(1, keepdims=True) * top_k
        self.solver = IncSolver(a)
        kd = np.array([{0: hidden, 1: hidden, 2: inter}[int(p)] for p in self.solver.rp])
        nc = np.array([{0: inter, 1: inter, 2: hidden}[int(p)] for p in self.solver.rp])
        bh = np.zeros(self.solver.R, np.int64)
        for pi, p in enumerate(PROJS):
            m = self.solver.rp == pi
            bh[m] = (self.base_tier[p][self.solver.rl[m], self.solver.re[m]] == 0).sum(-1) * BLK
        self.solver.set_base(bh, kd, nc)
        self.n0 = float(n0)
        self.device = torch.device(device)
        self.fmt = fmt
        self.log_path = log_path
        self.enabled = enabled
        self.reader = BlockReader(ckpt_dir) if ckpt_dir else None
        self.max_stage_blocks = int(max_stage_blocks)
        # per-(layer, proj) capacity: equal bytes per layer, split evenly over the three projections
        blk_bytes = {p: CODE_ROWS * self.N[p] + self.N[p] for p in PROJS}
        per_lp = budget_bytes / num_layers / 3
        self.cap = {p: max(1, int(per_lp // blk_bytes[p])) for p in PROJS}
        self.blk_bytes = blk_bytes
        self.arenas: dict = {}
        self.handles: dict = {}
        self.tiers: dict = {}
        self._poisoned: dict = {}      # (l, p, e, blk) -> (tier, rows np, orig values tensor)
        self.recorder = None
        self._job: Optional[Job] = None
        self._thread = None
        self._seq = 0
        self._initialized = False
        self.stats: list = []
        self._last_prefill = None
        self.max_jobs = 0          # 0 = unlimited (parity tests freeze the placement after N jobs)
        # bounded migration per job (MB of H2D; the load-time fill is unbounded) and per decode step
        self.max_job_bytes = float(os.environ.get("SGLANG_PRISM_REPLAN_MAX_JOB_MB", "1024")) * 2 ** 20
        self.layers_per_step = int(os.environ.get("SGLANG_PRISM_REPLAN_LAYERS_PER_STEP", "6"))
        self.w_prefill = float(os.environ.get("SGLANG_PRISM_REPLAN_W_PREFILL", "1.0"))
        self._rowmap: dict = {}
        self._in_prefill = False
        self._dtiers: dict = {}
        self._wskip: dict = {}
        self._warm_store: dict = {}
        self._ktmask: dict = {}
        self._ktmask_saved = None
        self.dump_path = None      # write placement_dump() after every apply
        self._scratch = {p: (torch.empty(self.cap[p] * CODE_ROWS, self.N[p], dtype=torch.uint8, device=self.device),
                             torch.empty(self.cap[p], self.N[p], dtype=torch.uint8, device=self.device))
                         for p in PROJS}
        logger.info("[prism] turn re-plan: delta tier %.2f GB, cap blocks/layer gate %d up %d down %d, n0 %g",
                    budget_bytes / 1e9, self.cap["gate"], self.cap["up"], self.cap["down"], self.n0)

    # ── registration (load time) ──────────────────────────────────────────────
    def register_layer(self, layer: int, tiers, cold_backend) -> None:
        from sglang.srt.layers.moe.prism.plan import Proj, Tier
        from sglang.srt.layers.moe.prism.tiers import ResidentGateUp, ResidentTier
        from sglang.srt.layers.moe.prism.weights import TierShard

        dev = self.device
        ar = {}
        for p in PROJS:
            cap, n = self.cap[p], self.N[p]
            ar[p] = _ProjArena(cap=cap, n=n,
                               codes=torch.zeros(cap * CODE_ROWS, n, dtype=torch.uint8, device=dev),
                               scales=torch.zeros(cap, n, dtype=torch.uint8, device=dev),
                               row_off=torch.zeros(self.E + 1, dtype=torch.int32, device=dev),
                               k_index=torch.zeros(cap * BLK, dtype=torch.int32).to(torch.uint16).to(dev))
        self.arenas[layer] = ar

        def shard(p):
            a = ar[p]
            return TierShard(w_flat=a.codes, row_off=a.row_off, k_index=a.k_index, contiguous=False,
                             fmt=self.fmt, s_flat=a.scales, k_max=self.K[p])
        self.tiers[layer] = {"gateup": ResidentGateUp(shard("gate"), shard("up")),
                             "down": ResidentTier(shard("down"))}
        # static-tier handles
        pj = {"gate": Proj.GATE, "up": Proj.UP, "down": Proj.DOWN}
        wa, wi, ct, ci = {}, {}, {}, {}
        gu_w = tiers.gateup.get(Tier.WARM)
        dn_w = tiers.down.get(Tier.WARM)
        for p in PROJS:
            run = gu_w if p != "down" else dn_w
            spec = shard_ = None
            if run is not None:
                if p == "down":
                    spec, shard_ = getattr(run, "spec", None), run.shard
                else:
                    spec = getattr(run, "gate_spec" if p == "gate" else "up_spec", None)
                    shard_ = run.gate if p == "gate" else run.up
            wa[p] = None if spec is None else spec.a
            wi[p] = None if shard_ is None else (shard_.row_off.cpu().numpy().astype(np.int64),
                                                 shard_.k_index.cpu().to(torch.int32).numpy().astype(np.int64))
            ct[p], ci[p] = (None, None)
            if cold_backend is not None:
                tbl, idx = cold_backend.replan_handles(layer, pj[p])
                ct[p], ci[p] = tbl, idx
        self.handles[layer] = _LayerHandles(wa, wi, ct, ci)
        # whole-expert skip (decode): warm runners that accept a dummy expert id E with no rows,
        # per-phase skip vectors, and a kt expert mask (pinned u8 [E]; set = kt skips that expert)
        import dataclasses
        from sglang.srt.layers.moe.prism.tiers import LayerTiers

        def ext(obj):
            kw = {}
            for f_ in dataclasses.fields(obj):
                v = getattr(obj, f_.name)
                if f_.name in ("gate", "up", "shard"):
                    kw[f_.name] = dataclasses.replace(v, row_off=torch.cat([v.row_off, v.row_off[-1:]]))
                elif f_.name in ("gate_spec", "up_spec", "spec") and v is not None:
                    kw[f_.name] = dataclasses.replace(v, thr=torch.cat([v.thr, v.thr[-1:]], 0))
            return dataclasses.replace(obj, **kw)
        gu = dict(tiers.gateup); dn = dict(tiers.down)
        if Tier.WARM in gu:
            gu[Tier.WARM] = ext(gu[Tier.WARM])
        if Tier.WARM in dn:
            dn[Tier.WARM] = ext(dn[Tier.WARM])
        self._dtiers[layer] = LayerTiers(gateup=gu, down=dn)
        self._wskip[layer] = (torch.zeros(self.E, dtype=torch.bool, device=dev), torch.zeros(self.E, dtype=torch.bool, device=dev))
        self._warm_store[layer] = {}
        for p in PROJS:
            run = gu_w if p != "down" else dn_w
            if run is not None:
                sh = run.shard if p == "down" else (run.gate if p == "gate" else run.up)
                self._warm_store[layer][p] = (sh.w_flat, sh.s_flat)
        for p in PROJS:
            for tier in (1, 2):
                self._block_rows(layer, p, tier)
        self._ktmask[layer] = None
        kt_skip = __import__("os").environ.get("SGLANG_PRISM_REPLAN_KT_SKIP", "1") == "1"
        if kt_skip and cold_backend is not None and hasattr(cold_backend, "set_layer_gpu_experts_mask"):
            m = torch.zeros(self.E, dtype=torch.uint8, pin_memory=dev.type == "cuda")
            try:
                cold_backend.set_layer_gpu_experts_mask(layer, m)
                self._ktmask[layer] = m
            except Exception:
                logger.warning("[prism] turn re-plan: L%d kt expert mask unavailable; promoted experts stay on kt", layer)
        if cold_backend is not None:
            # kt's pair mask is `max(e, 0) >= thr^2` (NaN -> 0): a zero threshold (dense hash layers, or a
            # slot whose budget clips to s = 0) would keep a poisoned pair.  thr >= THR_FLOOR fixes that;
            # THR_FLOOR^2 = 1e-36 is still a normal fp32, so only exact-zero pairs are affected -- PROVIDED the
            # score weights are non-zero.  The calibration has all-zero wn/pair_dot tables for the hash layers
            # (0-2: it calibrates the routed-by-score layers only), where every pair's energy is 0 and the
            # threshold 0; the floor alone would drop every cold pair there.  For such a table, set a = wn^2 = 1
            # (c stays 0): energy = x0^2 + x1^2 > 0 for every pair that contributes, so at thr = THR_FLOOR the
            # mask still keeps all of them, and a NaN-poisoned pair is still skipped.
            for p in PROJS:
                t = ct[p]
                if t is not None and t.numel() and not bool((t != 0).any()):
                    t.fill_(1.0)
                    logger.info("[prism] turn re-plan: L%d %s kt score table is all zero (uncalibrated layer) "
                                "-> a := 1 so the threshold floor keeps every live pair", layer, p)
            n = cold_backend.replan_thr_floor(layer, THR_FLOOR)
            if n:
                logger.info("[prism] turn re-plan: L%d kt threshold floor applied to %d entries", layer, n)

    # ── step path ─────────────────────────────────────────────────────────────
    def decode_tiers(self, layer, tiers, ids):
        """Decode tiers (WARM accepts the dummy id) and the warm ids of each phase: an expert whose warm
        rows of that phase are all in the delta tier gets id E (no rows, no work in the warm GEMV)."""
        dt = self._dtiers.get(layer)
        if dt is None:
            return tiers, None, None
        sgu, sdn = self._wskip[layer]
        idl = ids.long()
        dummy = torch.full_like(idl, self.E)
        return dt, torch.where(sgu[idl], dummy, idl), torch.where(sdn[idl], dummy, idl)

    def run_gateup(self, layer, hidden, topk_ids, topk_w32, m, k, inter):
        buf = torch.empty(m, k, 2 * inter, dtype=torch.bfloat16, device=hidden.device)
        self.tiers[layer]["gateup"].run(hidden, topk_ids, topk_w32, buf, inter, masking=False)
        return buf

    def run_down(self, layer, act2d, topk_ids, topk_w32, m, k, h):
        buf = torch.empty(m, k, h, dtype=torch.bfloat16, device=act2d.device)
        self.tiers[layer]["down"].run(act2d, topk_ids, topk_w32, buf, 0, x_row_is_pair=True, masking=False)
        return buf

    # ── re-plan ───────────────────────────────────────────────────────────────
    def _counts(self):
        r = self.recorder
        d = r.route.to("cpu").numpy().astype(np.float64)
        pf = r.route_prefill.to("cpu").numpy().astype(np.float64)
        return d, pf

    def plan_target(self, f: np.ndarray):
        """-> ({(l, p): sorted [(e, blk)]}, predicted objective us, {p: block value [L, E, nb]}).
        Blocks the re-solved plan wants hot and the base plan does not hold hot, trimmed per
        (layer, proj) to the arena capacity by block value f[l, e] * q_blk (host live bytes saved
        per token)."""
        idx, lat = self.solver.solve(f)
        hot = self.solver.hot_rows(idx)
        target, vals = {}, {}
        for pi, p in enumerate(PROJS):
            nb_all = self.K[p] // BLK
            nb = hot[:, :, pi] // BLK                            # [L, E] desired hot blocks
            rank = np.empty_like(self.order[p], dtype=np.int64)  # rank of each block in importance order
            L_, E_, _ = rank.shape
            np.put_along_axis(rank, self.order[p].astype(np.int64),
                              np.broadcast_to(np.arange(nb_all), (L_, E_, nb_all)), axis=-1)
            want = rank < nb[:, :, None]
            prom = want & (self.base_tier[p] != 0)
            val = f[:, :, None] * self.qblk[p]
            vals[p] = val
            for l in range(self.L):
                es, bs = np.nonzero(prom[l])
                if es.size > self.cap[p]:
                    keep = np.argsort(-val[l, es, bs], kind="stable")[: self.cap[p]]
                    es, bs = es[keep], bs[keep]
                o = np.lexsort((bs, es))
                target[(l, p)] = list(zip(es[o].tolist(), bs[o].tolist()))
        return target, lat, vals

    def diff_capped(self, desired, cur, vals, max_bytes):
        """Bounded migration: the highest-value adds up to max_bytes (all if None); a current block
        leaves only when its (layer, proj) arena needs the room (lowest value first, never one the new
        plan wants).  Returns (target, adds, removes) per (l, p)."""
        cand = []
        for key, D in desired.items():
            l, p = key
            for e, b in set(D) - set(cur.get(key, [])):
                cand.append((float(vals[p][l, e, b]), key, e, b))
        cand.sort(key=lambda t: -t[0])
        take, used = {}, 0
        for v, key, e, b in cand:
            nbytes = self.blk_bytes[key[1]]
            if max_bytes is not None and used + nbytes > max_bytes:
                continue
            take.setdefault(key, []).append((e, b)); used += nbytes
        target, adds, removes = {}, {}, {}
        for key, D in desired.items():
            l, p = key
            C = set(cur.get(key, [])); A = take.get(key, [])
            need = len(C) + len(A) - self.cap[p]
            R = []
            if need > 0:
                rc = sorted(C - set(D), key=lambda eb: float(vals[p][l, eb[0], eb[1]]))
                R = rc[:need]
            newset = (C - set(R)) | set(A)
            target[key] = sorted(newset); adds[key] = sorted(A); removes[key] = sorted(R)
        return target, adds, removes

    def start_job(self, sync: bool = False, prior_only: bool = False) -> Job:
        self._seq += 1
        job = Job(seq=self._seq, t_start=time.perf_counter())
        if prior_only or self.recorder is None:
            dc = np.zeros((self.L, self.E)); pc = np.zeros((self.L, self.E))
        else:
            dc, pc_cum = self._counts()
            # past decode (all turns) + this turn's prefill only (the prefill counters are cumulative)
            last = self._last_prefill if self._last_prefill is not None else np.zeros_like(pc_cum)
            pc = np.maximum(pc_cum - last, 0)
            self._last_prefill = pc_cum
        d_tok = dc[0].sum() / self.top_k
        p_tok = pc[0].sum() / self.top_k
        job.tokens = int(d_tok)
        cur = {key: list(a.content) for key, a in
               (((l, p), self.arenas[l][p]) for l in self.arenas for p in PROJS)}
        max_bytes = None if prior_only else self.max_job_bytes

        def work():
            try:
                t0 = time.perf_counter()
                f = estimate_freq(self.prior, self.n0, dc, d_tok, pc, p_tok, self.top_k, w_prefill=self.w_prefill)
                desired, lat, vals = self.plan_target(f)
                job.pred_lat_us = lat / 1e3
                target, adds, removes = self.diff_capped(desired, cur, vals, max_bytes)
                job.pending_bytes = int(sum(len(set(D) - set(target[k])) * self.blk_bytes[k[1]]
                                            for k, D in desired.items()))
                job.target, job.removes = target, removes
                nstage = {p: 0 for p in PROJS}
                for key in sorted(adds):
                    l, p = key
                    job.adds[key] = [(e, b, nstage[p] + i) for i, (e, b) in enumerate(adds[key])]
                    nstage[p] += len(adds[key])
                job.solve_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                pin = self.device.type == "cuda"
                for p in PROJS:
                    n = nstage[p]
                    job.staged[p] = (torch.empty(max(n, 1), CODE_ROWS, self.N[p], dtype=torch.uint8, pin_memory=pin),
                                     torch.empty(max(n, 1), 1, self.N[p], dtype=torch.uint8, pin_memory=pin))
                for (l, p), lst in job.adds.items():
                    ws = self._warm_store.get(l, {}).get(p)
                    if ws is not None and lst:
                        # warm rows already sit in pinned host memory in the GPU format: one gather per key
                        wrows = self._rowmap.get((l, p, 1))
                        arr = np.array(lst, np.int64)
                        sel = (self.base_tier[p][l, arr[:, 0], arr[:, 1]] == 1)
                        if wrows is not None:
                            sel &= wrows[arr[:, 0], arr[:, 1]] >= 0
                        if sel.any():
                            blk = torch.as_tensor(wrows[arr[sel, 0], arr[sel, 1]] // BLK)
                            js = torch.as_tensor(arr[sel, 2])
                            job.staged[p][0][js] = ws[0].view(-1, CODE_ROWS, ws[0].shape[1])[blk]
                            job.staged[p][1][js] = ws[1].view(-1, 1, ws[1].shape[1])[blk]
                            job.n_from_warm += int(sel.sum())
                        lst = [t for t, s_ in zip(lst, sel) if not s_]
                    by_e = {}
                    for e, b, j in lst:
                        by_e.setdefault(e, []).append((b, j))
                    for e, bj in by_e.items():
                        while self._in_prefill:      # never compete with a prefill for host memory / the GIL
                            time.sleep(0.002)
                        c, s = self.reader.blocks(l, e, p, [b for b, _ in bj])
                        js = torch.as_tensor([j for _, j in bj])
                        job.staged[p][0][js] = c
                        job.staged[p][1][js] = s
                job.stage_s = time.perf_counter() - t1
            except Exception as err:  # a re-plan fault must never take the server down
                job.error = repr(err)
                logger.exception("[prism] turn re-plan job %d failed", job.seq)
            finally:
                job.done.set()

        self._job = job
        if sync:
            work()
        else:
            self._thread = threading.Thread(target=work, name=f"prism-replan-{job.seq}", daemon=True)
            self._thread.start()
        return job

    # ── static-tier row maps (built once per layer) ────────────────────────────
    def _block_rows(self, l, p, tier):
        """[E, nb] store row of each block's first row in its static tier (-1 = not there); the 32 rows
        of a block are contiguous and ascending there (the loader gathers whole 32-row blocks)."""
        key = (l, p, tier)
        m = self._rowmap.get(key)
        if m is not None:
            return m
        h = self.handles[l]
        idx = h.warm_index[p] if tier == 1 else h.cold_index[p]
        nb = self.K[p] // BLK
        m = np.full((self.E, nb), -1, np.int64)
        if idx is not None:      # vectorized: a block start is a row whose 32 rows run k0..k0+31 in one expert
            ro, ki = idx[0], idx[1]
            n = ki.size
            if n:
                real_end = (ro[1:] if len(idx) <= 2 else ro[:-1] + idx[2])
                owner = np.repeat(np.arange(self.E), np.diff(ro))
                pos = np.arange(n)
                st = np.nonzero((ki % BLK == 0) & (pos + BLK - 1 < n))[0]
                if st.size:
                    endp = st + BLK - 1
                    ok = (ki[endp] == ki[st] + BLK - 1) & (owner[endp] == owner[st]) & (endp < real_end[owner[st]])
                    d = np.diff(ki)
                    if ok.any():   # every step inside the block must be +1 (cumulative check)
                        good = np.concatenate([[0], np.cumsum(d == 1)])
                        ok &= (good[endp] - good[st]) == BLK - 1
                    st = st[ok]
                    m[owner[st], ki[st] // BLK] = st
        self._rowmap[key] = m
        return m

    def _table(self, l, p, tier):
        h = self.handles[l]
        return h.warm_spec_a[p] if tier == 1 else h.cold_table[p]

    def _poison_batch(self, l, p, blocks):
        """NaN the static-tier score rows of these blocks (one gather + one scatter per tier)."""
        if not blocks or os.environ.get("SGLANG_PRISM_REPLAN_DEBUG_NOPOISON") == "1":
            return
        eb = np.array(blocks, np.int64)
        tiers = self.base_tier[p][l, eb[:, 0], eb[:, 1]]
        for tier in (1, 2):
            sel = eb[tiers == tier]
            if not len(sel):
                continue
            starts = self._block_rows(l, p, tier)[sel[:, 0], sel[:, 1]]
            if (starts < 0).any():
                bad = sel[starts < 0][0]
                raise RuntimeError(f"L{l} {p} e{bad[0]} block {bad[1]}: not a contiguous 32-row block in tier {tier}")
            t = self._table(l, p, tier)
            if t is None:
                raise RuntimeError(f"L{l} {p}: no live score table for tier {tier}")
            rows = torch.as_tensor((starts[:, None] + np.arange(BLK)[None]).reshape(-1), device=t.device)
            orig = t[rows].reshape(len(sel), BLK).cpu().numpy()
            for (e, b), o in zip(sel.tolist(), orig):
                self._poisoned[(l, p, e, b)] = (tier, o)
            t[rows] = float("nan")

    def _restore_batch(self, l, p, blocks):
        if not blocks:
            return
        groups = {1: ([], []), 2: ([], [])}
        for e, b in blocks:
            ent = self._poisoned.pop((l, p, e, b), None)
            if ent is None:
                continue
            tier, o = ent
            groups[tier][0].append((e, b)); groups[tier][1].append(o)
        for tier, (ebs, origs) in groups.items():
            if not ebs:
                continue
            eb = np.array(ebs, np.int64)
            starts = self._block_rows(l, p, tier)[eb[:, 0], eb[:, 1]]
            t = self._table(l, p, tier)
            rows = torch.as_tensor((starts[:, None] + np.arange(BLK)[None]).reshape(-1), device=t.device)
            t[rows] = torch.as_tensor(np.stack(origs).reshape(-1), device=t.device, dtype=t.dtype)

    # kept for the unit tests: per-block view of the static rows
    def _static_rows(self, l, p, e, b):
        tier = int(self.base_tier[p][l, e, b])
        if tier == 0:
            return tier, None
        s = self._block_rows(l, p, tier)[e, b]
        return tier, (None if s < 0 else s + np.arange(BLK))

    def _apply_key(self, job, l, p):
        a = self.arenas[l][p]
        tgt = job.target[(l, p)]
        adds, rems = job.adds.get((l, p), []), job.removes.get((l, p), [])
        if not adds and not rems:
            return 0, 0
        nbk = self.K[p] // BLK
        self._restore_batch(l, p, rems)
        old = np.array([e * nbk + b for e, b in a.content], np.int64)
        tg = np.array([e * nbk + b for e, b in tgt], np.int64)
        ad = np.array([e * nbk + b for e, b, _ in adds], np.int64)
        aj = np.array([j for _, _, j in adds], np.int64)
        in_old = np.isin(tg, old)
        old_order = np.argsort(old)
        src_old = old_order[np.searchsorted(old[old_order], tg[in_old])] if in_old.any() else np.zeros(0, np.int64)
        dst_old = np.nonzero(in_old)[0]
        dst_new = np.nonzero(~in_old)[0]
        sc_codes, sc_scales = self._scratch[p]
        cv = sc_codes.view(a.cap, CODE_ROWS, a.n); sv = sc_scales.view(a.cap, 1, a.n)
        ac = a.codes.view(a.cap, CODE_ROWS, a.n); asv = a.scales.view(a.cap, 1, a.n)
        dev = self.device
        if dst_old.size:
            so = torch.as_tensor(src_old, device=dev); do = torch.as_tensor(dst_old, device=dev)
            cv[do] = ac[so]; sv[do] = asv[so]
        if dst_new.size:
            ad_order = np.argsort(ad)
            jn = aj[ad_order[np.searchsorted(ad[ad_order], tg[dst_new])]]
            j0, j1 = int(jn.min()), int(jn.max()) + 1    # one contiguous slice of the pinned staging
            cuda = dev.type == "cuda"
            c_dev = job.staged[p][0][j0:j1].to(dev, non_blocking=cuda)
            s_dev = job.staged[p][1][j0:j1].to(dev, non_blocking=cuda)
            sn = torch.as_tensor(jn - j0, device=dev); dn = torch.as_tensor(dst_new, device=dev)
            cv[dn] = c_dev[sn]; sv[dn] = s_dev[sn]
        n = len(tgt)
        if n:
            a.codes[: n * CODE_ROWS].copy_(sc_codes[: n * CODE_ROWS])
            a.scales[:n].copy_(sc_scales[:n])
        cnt = np.bincount(tg // nbk, minlength=self.E) * BLK if n else np.zeros(self.E, np.int64)
        ro = np.zeros(self.E + 1, np.int32); ro[1:] = np.cumsum(cnt)
        a.row_off.copy_(torch.as_tensor(ro))
        if n:
            ki = ((tg % nbk)[:, None] * BLK + np.arange(BLK)[None]).reshape(-1)
            a.k_index[: n * BLK].copy_(torch.as_tensor(ki.astype(np.int32)).to(torch.uint16))
        self._poison_batch(l, p, [(e, b) for e, b, _ in adds])
        a.content = list(tgt)
        return len(adds), len(rems)

    def _update_skips(self, l):
        """Expert-level skip after layer l changed: warm phase skip when every warm block of that phase is
        in the delta tier; kt expert mask when every cold block of all three projections is."""
        if l not in self._wskip:
            return None
        # SGLANG_PRISM_REPLAN_WARM_SKIP=0: never take fully promoted experts off the warm/kt path (the fix3
        # behaviour; with SGLANG_PRISM_REPLAN_KT_SKIP=0 and SCAN_NS_PER_KB=0 the re-plan equals fix3).
        if __import__("os").environ.get("SGLANG_PRISM_REPLAN_WARM_SKIP", "1") != "1":
            return 0, 0, 0
        promoted = {}
        for p in PROJS:
            nb = self.K[p] // BLK
            m = np.zeros((self.E, nb), bool)
            for e, b in self.arenas[l][p].content:
                m[e, b] = True
            promoted[p] = m
        def full(tier, projs):
            ok = np.ones(self.E, bool); any_rows = np.zeros(self.E, bool)
            for p in projs:
                t = self.base_tier[p][l] == tier
                ok &= ~(t & ~promoted[p]).any(-1)
                any_rows |= t.any(-1)
            return ok & any_rows
        sgu, sdn = self._wskip[l]
        sgu.copy_(torch.as_tensor(full(1, ("gate", "up"))))
        sdn.copy_(torch.as_tensor(full(1, ("down",))))
        fc = full(2, PROJS)
        if self._ktmask.get(l) is not None:
            if self._ktmask_saved is not None:          # inside a prefill: update the saved decode copy
                self._ktmask_saved[l] = torch.as_tensor(fc.astype(np.uint8))
            else:
                self._ktmask[l].copy_(torch.as_tensor(fc.astype(np.uint8)))
        return int(sgu.sum()), int(sdn.sum()), int(fc.sum())

    def apply_job(self, job: Job, layers=None) -> Optional[dict]:
        """Main thread, between decode steps.  `layers`: apply only these layers now (the rest on later
        steps, bounding the per-step stall); returns the stats row once the whole job is applied."""
        t0 = time.perf_counter()
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize()          # every stream: in-flight replays (and their kt host nodes) done
        if not hasattr(job, "pending"):
            job.pending = sorted({l for l, _ in job.target})
            job.apply_s = 0.0; job.nadd = job.nrem = 0; job.steps = 0; job.max_step_s = 0.0
        todo = job.pending if layers is None else [l for l in job.pending if l in set(layers)]
        for l in todo:
            for p in PROJS:
                if (l, p) in job.target:
                    na, nr = self._apply_key(job, l, p)
                    job.nadd += na; job.nrem += nr
            self._update_skips(l)
        job.pending = [l for l in job.pending if l not in set(todo)]
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        job.apply_s += dt; job.steps += 1; job.max_step_s = max(job.max_step_s, dt)
        if job.pending:
            return None
        resident = sum(len(self.arenas[l][p].content) * self.blk_bytes[p] for l in self.arenas for p in PROJS)
        row = {"seq": job.seq, "tokens": job.tokens, "adds": job.nadd, "removes": job.nrem,
               "h2d_bytes": int(sum(len(v) * self.blk_bytes[q] for (l, q), v in job.adds.items())),
               "resident_bytes": int(resident), "pred_lat_us": round(job.pred_lat_us, 1),
               "solve_s": round(job.solve_s, 4), "stage_s": round(job.stage_s, 3),
               "apply_s": round(job.apply_s, 4), "apply_steps": job.steps, "max_step_stall_s": round(job.max_step_s, 4),
               "wait_s": round(time.perf_counter() - job.t_start, 2), "pending_bytes": job.pending_bytes,
               "from_warm_store": job.n_from_warm, "skips": self._skip_counts(),
               "error": job.error, "t": time.time()}
        self.stats.append(row)
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        logger.info("[prism] turn re-plan applied: %s", row)
        if self.dump_path:
            self.placement_dump(self.dump_path)
        return row

    # ── hooks ─────────────────────────────────────────────────────────────────
    def on_prefill_start(self) -> None:
        """First MoE layer of an eager prefill forward: pause the staging reads until it ends, and turn the
        kt expert masks off (prefill computes every row in its static tier)."""
        self._in_prefill = True
        if self._ktmask_saved is None:
            self._ktmask_saved = {l: m.clone() for l, m in self._ktmask.items() if m is not None}
            for m in self._ktmask.values():
                if m is not None:
                    m.zero_()

    def on_prefill_end(self) -> None:
        """End of an eager prefill forward (all layers ran): start the turn's job if none is running.
        The very first prefill (the server's warm-up request) also does the load-time fill, synchronously,
        so no measured request pays for it."""
        self._in_prefill = False
        if self._ktmask_saved is not None:
            for l, m in self._ktmask_saved.items():
                self._ktmask[l].copy_(m)
            self._ktmask_saved = None
        if not self.enabled:
            return
        if not self._initialized:
            self._initial_fill()
            return
        if not getattr(self, "turn_enabled", True):
            return
        if self._job is not None:
            self._turn_pending = True   # solve this turn as soon as the job in flight is applied
            return
        if self.max_jobs and self._seq >= self.max_jobs:
            return
        self.start_job()

    def _initial_fill(self) -> None:
        try:
            job = self.start_job(sync=True, prior_only=True)
            self._job = None
            if job.error is None:
                self.apply_job(job)
        except Exception:
            logger.exception("[prism] turn re-plan initial fill failed; re-plan disabled")
            self.enabled = False
        self._initialized = True

    def on_decode_step(self) -> None:
        """Before each decode graph replay: initial fill once, then apply a ready job."""
        if not self.enabled:
            return
        try:
            if not self._initialized:
                self._initial_fill()
                return
            job = self._job
            if job is not None and job.done.is_set():
                if job.error is not None:
                    self._job = None
                    return
                if not hasattr(job, "pending"):
                    job.pending = sorted({l for l, _ in job.target})
                    job.apply_s = 0.0; job.nadd = job.nrem = 0; job.steps = 0; job.max_step_s = 0.0
                chunk = job.pending[: self.layers_per_step] if self.layers_per_step > 0 else None
                if self.apply_job(job, layers=chunk) is not None:
                    self._job = None
                    if getattr(self, "_turn_pending", False) and not (self.max_jobs and self._seq >= self.max_jobs):
                        self._turn_pending = False
                        self.start_job()          # a turn boundary passed while that job was in flight
        except Exception:
            logger.exception("[prism] turn re-plan step hook failed; re-plan disabled")
            self.enabled = False

    def _skip_counts(self):
        gu = sum(int(v[0].sum()) for v in self._wskip.values()); dn = sum(int(v[1].sum()) for v in self._wskip.values())
        kt = sum(int(m.sum()) for m in self._ktmask.values() if m is not None)
        return {"warm_gu": gu, "warm_dn": dn, "kt": kt}

    def placement_dump(self, path: str) -> None:
        """Current delta content as JSON {layer: {proj: [[e, blk], ...]}} (for the static parity plan)."""
        out = {str(l): {p: [list(eb) for eb in self.arenas[l][p].content] for p in PROJS} for l in self.arenas}
        with open(path, "w") as fh:
            json.dump(out, fh)


def install_decode_hook(rp: TurnReplanner) -> bool:
    try:
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as m
    except Exception:
        logger.warning("[prism] turn re-plan: decode graph runner not importable; no hook")
        return False
    cls = m.DecodeCudaGraphRunner
    if getattr(cls.execute, "_prism_replan_hook", False):
        return True
    orig = cls.execute

    def execute(self, forward_batch, *a, **kw):
        rp.on_decode_step()
        return orig(self, forward_batch, *a, **kw)

    execute._prism_replan_hook = True
    cls.execute = execute
    return True
