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
    """32-row blocks of one routed expert projection, in the GPU store orientation."""

    def __init__(self, ckpt_dir: str):
        from sglang.srt.layers.moe.prism.checkpoint_reader import CheckpointReader

        self.r = CheckpointReader(ckpt_dir)

    def blocks(self, layer: int, e: int, p: str, blks) -> tuple:
        from sglang.srt.layers.moe.prism.checkpoint_reader import _CKPT_W, expert_rows

        nf = self.r.name_fmt
        w = self.r._get(nf.format(l=layer, e=e, w=_CKPT_W[p], kind="weight"))
        s = self.r._get(nf.format(l=layer, e=e, w=_CKPT_W[p], kind="scale"))
        codes, scales = expert_rows(w, s)          # [K/2, N], [K/32, N]
        b = torch.as_tensor(np.asarray(blks, np.int64))
        c = codes.view(-1, CODE_ROWS, codes.shape[1])[b]
        sc = scales.view(-1, 1, scales.shape[1])[b]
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
        if cold_backend is not None:
            # kt's pair mask is `max(e, 0) >= thr^2` (NaN -> 0): a zero threshold (dense hash layers, or a
            # slot whose budget clips to s = 0) would keep a poisoned pair.  thr >= THR_FLOOR fixes that;
            # THR_FLOOR^2 = 1e-36 is still a normal fp32, so only exact-zero pairs are affected.
            n = cold_backend.replan_thr_floor(layer, THR_FLOOR)
            if n:
                logger.info("[prism] turn re-plan: L%d kt threshold floor applied to %d entries", layer, n)

    # ── step path ─────────────────────────────────────────────────────────────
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
        """-> ({(l, p): sorted [(e, blk)]}, predicted objective us).  Blocks that the re-solved plan
        wants hot and the base plan does not hold hot, trimmed per (layer, proj) to the arena capacity
        by block value f[l, e] * q_blk (host live bytes saved per token)."""
        idx, lat = self.solver.solve(f)
        hot = self.solver.hot_rows(idx)
        target = {}
        for pi, p in enumerate(PROJS):
            nb_all = self.K[p] // BLK
            nb = hot[:, :, pi] // BLK                            # [L, E] desired hot blocks
            rank = np.empty_like(self.order[p], dtype=np.int64)  # rank of each block in importance order
            L_, E_, _ = rank.shape
            np.put_along_axis(rank, self.order[p].astype(np.int64),
                              np.broadcast_to(np.arange(nb_all), (L_, E_, nb_all)), axis=-1)
            want = rank < nb[:, :, None]
            prom = want & (self.base_tier[p] != 0)
            # keep >= 1 cold block per (layer, expert, proj) that has cold rows in the base plan: the kt
            # instance and the static-equivalent plan (parity reference) both need a non-empty cold set
            cold = self.base_tier[p] == 2
            pc = prom & cold
            full = (pc.sum(-1) == cold.sum(-1)) & (cold.sum(-1) > 0)
            if full.any():
                r = np.where(pc, rank, -1)
                last = r.argmax(-1)
                li, ei = np.nonzero(full)
                prom[li, ei, last[li, ei]] = False
            val = f[:, :, None] * self.qblk[p]
            for l in range(self.L):
                es, bs = np.nonzero(prom[l])
                if es.size > self.cap[p]:
                    keep = np.argsort(-val[l, es, bs], kind="stable")[: self.cap[p]]
                    es, bs = es[keep], bs[keep]
                o = np.lexsort((bs, es))
                target[(l, p)] = list(zip(es[o].tolist(), bs[o].tolist()))
        return target, lat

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

        def work():
            try:
                t0 = time.perf_counter()
                f = estimate_freq(self.prior, self.n0, dc, d_tok, pc, p_tok, self.top_k)
                target, lat = self.plan_target(f)
                job.pred_lat_us = lat / 1e3
                job.target = target
                nstage = {p: 0 for p in PROJS}
                for key, tgt in target.items():
                    old = set(cur.get(key, []))
                    new = set(tgt)
                    job.removes[key] = sorted(old - new)
                    adds = sorted(new - old)
                    l, p = key
                    lst = []
                    for e, b in adds:
                        lst.append((e, b, nstage[p])); nstage[p] += 1
                    job.adds[key] = lst
                job.solve_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                pin = self.device.type == "cuda"
                for p in PROJS:
                    n = nstage[p]
                    job.staged[p] = (torch.empty(max(n, 1), CODE_ROWS, self.N[p], dtype=torch.uint8, pin_memory=pin),
                                     torch.empty(max(n, 1), 1, self.N[p], dtype=torch.uint8, pin_memory=pin))
                for (l, p), lst in job.adds.items():
                    by_e = {}
                    for e, b, j in lst:
                        by_e.setdefault(e, []).append((b, j))
                    for e, bj in by_e.items():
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

    # poison / restore of the static tier rows of a block
    def _static_rows(self, l, p, e, b):
        k0 = b * BLK
        h = self.handles[l]
        tier = int(self.base_tier[p][l, e, b])
        idx = h.warm_index[p] if tier == 1 else h.cold_index[p] if tier == 2 else None
        if idx is None:
            return tier, None
        ro, ki = idx[0], idx[1]
        o0, o1 = int(ro[e]), int(ro[e + 1])
        if len(idx) > 2:                      # kt store: padding rows sit at the end of each expert
            o1 = o0 + int(idx[2][e])
        seg = ki[o0:o1]
        pos = np.nonzero((seg >= k0) & (seg < k0 + BLK))[0]
        if pos.size != BLK:
            raise RuntimeError(f"L{l} e{e} {p} block {b}: {pos.size} rows in tier {tier}, expected {BLK}")
        return tier, (o0 + pos).astype(np.int64)

    def _poison(self, l, p, e, b):
        if os.environ.get("SGLANG_PRISM_REPLAN_DEBUG_NOPOISON") == "1":   # negative control for parity tests only
            return
        tier, rows = self._static_rows(l, p, e, b)
        if rows is None:
            return
        h = self.handles[l]
        t = h.warm_spec_a[p] if tier == 1 else h.cold_table[p]
        if t is None:
            raise RuntimeError(f"L{l} {p}: no live score table for tier {tier}")
        r = torch.as_tensor(rows, device=t.device)
        self._poisoned[(l, p, e, b)] = (tier, r, t[r].clone())
        t[r] = float("nan")

    def _restore(self, l, p, e, b):
        ent = self._poisoned.pop((l, p, e, b), None)
        if ent is None:
            return
        tier, r, orig = ent
        h = self.handles[l]
        t = h.warm_spec_a[p] if tier == 1 else h.cold_table[p]
        t[r] = orig

    def apply_job(self, job: Job) -> dict:
        """Main thread, between decode steps."""
        t0 = time.perf_counter()
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.current_stream().synchronize()      # in-flight replays and their kt tasks done
        nadd = nrem = 0
        dev_staged = {}
        for p in PROJS:
            c, s = job.staged[p]
            dev_staged[p] = (c.to(self.device, non_blocking=cuda), s.to(self.device, non_blocking=cuda))
        for (l, p), tgt in job.target.items():
            a = self.arenas[l][p]
            adds, rems = job.adds.get((l, p), []), job.removes.get((l, p), [])
            if not adds and not rems:
                continue
            for e, b in rems:
                self._restore(l, p, e, b)
            old_pos = {eb: i for i, eb in enumerate(a.content)}
            add_pos = {(e, b): j for e, b, j in adds}
            sc_codes, sc_scales = self._scratch[p]
            src_old, dst_old, src_new, dst_new = [], [], [], []
            for i, eb in enumerate(tgt):
                if eb in old_pos:
                    src_old.append(old_pos[eb]); dst_old.append(i)
                else:
                    src_new.append(add_pos[eb]); dst_new.append(i)
            cv = sc_codes.view(a.cap, CODE_ROWS, a.n); sv = sc_scales.view(a.cap, 1, a.n)
            ac = a.codes.view(a.cap, CODE_ROWS, a.n); asv = a.scales.view(a.cap, 1, a.n)
            if src_old:
                so = torch.as_tensor(src_old, device=self.device); do = torch.as_tensor(dst_old, device=self.device)
                cv[do] = ac[so]; sv[do] = asv[so]
            if src_new:
                sn = torch.as_tensor(src_new, device=self.device); dn = torch.as_tensor(dst_new, device=self.device)
                cv[dn] = dev_staged[p][0][sn]; sv[dn] = dev_staged[p][1][sn]
            n = len(tgt)
            if n:
                a.codes[: n * CODE_ROWS].copy_(sc_codes[: n * CODE_ROWS])
                a.scales[:n].copy_(sc_scales[:n])
            cnt = np.bincount(np.array([e for e, _ in tgt], np.int64), minlength=self.E) * BLK if n else np.zeros(self.E, np.int64)
            ro = np.zeros(self.E + 1, np.int32); ro[1:] = np.cumsum(cnt)
            a.row_off.copy_(torch.as_tensor(ro), non_blocking=False)
            if n:
                ki = (np.array([b for _, b in tgt], np.int64)[:, None] * BLK + np.arange(BLK)[None]).reshape(-1)
                a.k_index[: n * BLK].copy_(torch.as_tensor(ki.astype(np.int32)).to(torch.uint16))
            for e, b, _ in adds:
                self._poison(l, p, e, b)
            a.content = list(tgt)
            nadd += len(adds); nrem += len(rems)
        if cuda:
            torch.cuda.current_stream().synchronize()
        resident = sum(len(self.arenas[l][p].content) * self.blk_bytes[p] for l in self.arenas for p in PROJS)
        row = {"seq": job.seq, "tokens": job.tokens, "adds": nadd, "removes": nrem,
               "h2d_bytes": int(sum(len(v) * self.blk_bytes[q] for (l, q), v in job.adds.items())),
               "resident_bytes": int(resident), "pred_lat_us": round(job.pred_lat_us, 1),
               "solve_s": round(job.solve_s, 4), "stage_s": round(job.stage_s, 3),
               "apply_s": round(time.perf_counter() - t0, 4), "error": job.error, "t": time.time()}
        self.stats.append(row)
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        logger.info("[prism] turn re-plan applied: %s", row)
        if self.dump_path:
            self.placement_dump(self.dump_path)
        return row

    # ── hooks ─────────────────────────────────────────────────────────────────
    def on_prefill_end(self) -> None:
        """End of an eager prefill forward (all layers ran): start the turn's job if none is running."""
        if not self.enabled or not self._initialized or not getattr(self, "turn_enabled", True):
            return
        if self._job is not None and not self._job.done.is_set():
            return
        if self._job is not None and self._job.done.is_set():
            return   # a finished job is waiting for its decode-step apply; keep it
        if self.max_jobs and self._seq >= self.max_jobs:
            return
        self.start_job()

    def on_decode_step(self) -> None:
        """Before each decode graph replay: initial fill once, then apply a ready job."""
        if not self.enabled:
            return
        try:
            if not self._initialized:
                job = self.start_job(sync=True, prior_only=True)
                self._job = None
                if job.error is None:
                    self.apply_job(job)
                self._initialized = True
                return
            job = self._job
            if job is not None and job.done.is_set():
                self._job = None
                if job.error is None:
                    self.apply_job(job)
        except Exception:
            logger.exception("[prism] turn re-plan step hook failed; re-plan disabled")
            self.enabled = False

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
