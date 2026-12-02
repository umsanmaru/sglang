"""Per-turn row-level re-plan of the hot tier (decode only). Env-gated, default off.

What it is
----------
The static plan's tiers stay as loaded (every row of every expert lives in exactly one of hot / warm /
cold, so prefill is unchanged).  On top of it, a fixed VRAM budget holds a **delta tier**: 32-row blocks
of any (layer, expert, proj), in the GPU store format, run by the same dense worklist GEMV as the hot
tier.  At every turn boundary the placement is re-solved with the **planner objective** (the planner's v4
cost model) on the session's routing so far (calibration prior worth ``n0`` tokens + past decode + prefill
so far, causal): the per-region Pareto sets dumped from the planner are re-weighted by f_new / f_prior
(region cost = per-call cost x routing frequency) and the Lagrangian pick is redone (no re-enumeration).
The rows that the new plan wants hot but the base plan keeps in warm or cold are the delta tier's content;
only the diff moves.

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

The delta tier is dense, like the hot tier (with or without the threshold controller): a promoted row
is computed at every decode step, also when its static tier's sparsity mask would have dropped it.  So
promotion changes the computed set (more rows kept than the plan's mask), and the reference of the GPU
tests is the static plan with those rows hot.

Threshold controller (plan ``sparsity.controller``, thr_ctrl.py "With the turn re-plan")
---------------------------------------------------------------------------------------
Promoted rows are hot rows for the controller too: counted in neither kept nor total, so it sees the
counts of the static plan in which they are hot, and holds the budget p on the remaining warm/cold rows
(raising alpha there; p becomes unreachable, alpha -> alpha_max, once the host share of K is below p).
With the controller on (register_layer gets the layer's LayerThresholdState):
* Counting: the static tiers still scan (and count in total, never as kept) their poisoned rows, except
  for an expert a static tier skips entirely (warm dummy id, kt expert mask).  After every placement
  change the re-planner writes, per expert, the mask units of its promoted rows that a static tier still
  scans into the controller's prom_units table, at the same consistency point as the skip masks; the
  step kernel takes them off total for the routed experts.  The kt part assumes that kt builds no mask
  (and counts nothing) for a masked expert on the decode path, as the kt build this stack pins does
  (test_turn_replan_thr_ctrl_skip_gpu.py fails otherwise).
* kt threshold floor: kt reads the controller's host tables, which the controller rewrites every window.
  attach_replan makes every rewrite max(calib * alpha, THR_FLOOR), so the floor survives any alpha
  (calib * alpha alone would put the zero slots back at 0, where kt keeps a poisoned pair: computed twice).
  It is applied after the alpha scaling and to the host table only, because folding it into the
  calibrated copy would also move the device table (GPU masks need no floor) and alpha < 1 would scale
  the floor down to a subnormal square.
* Warm decode tiers keep reading the live device table: the dummy expert id E uses the table's extra row
  E (thr_ctrl.LayerThresholdState), not a private copy.

Migration
---------
The job (solve + diff + read of the added blocks from the checkpoint into pinned staging) runs on a CPU
thread, started at the end of a prefill forward (the turn's prefill).  It is applied by a hook before a
decode CUDA-graph replay (never during prefill): stream sync, H2D of the added blocks, per-layer
compaction of the delta arena (device-to-device), row_off / k_index rewrite, table poison / restore.
All device buffers keep their addresses, so captured graphs stay valid.
Where the added blocks come from: warm-tier blocks from the pinned warm store; cold-tier blocks from kt's
in-memory cold slab (cold_slab_reader.py, exact bytes, no disk) when SGLANG_PRISM_REPLAN_COLD_SOURCE=auto|slab
finds a known slab layout and the start-up self-check against the checkpoint passes, else from the
checkpoint (BlockReader).  One INFO line at start-up names the source and why.

Overhead controls (runtime/config.py, all default off = the behaviour above; see ReplanOpts)
------------------------------------------------------------------------------------------
* SGLANG_PRISM_REPLAN_STAGE_LIGHT=1: the staging thread uses no torch CPU kernels (whose OpenMP team
  of up to 4 threads competed with the scheduler, kt's job-distributor thread and the tokenizer on the
  4 CPUs the server was pinned to in that measurement: decode ran ~17x slower while a job read the cold
  checkpoint).  It reads each expert tensor with one pread (kernel readahead, POSIX_FADV_WILLNEED for the
  next ones), gathers the block columns with numpy, and writes into one pinned staging buffer allocated at load.
  SGLANG_PRISM_REPLAN_STAGE_CPUS / _STAGE_NICE pin / deprioritize that thread.
* SGLANG_PRISM_REPLAN_MIN_DECODE_TOKENS=N: no job while fewer than N decode tokens arrived since the
  last one (a 3-token warm-up request starts nothing); the routing evidence carries over.  It counts decode
  tokens only, so the first request after a load (or a reset) never starts a job at its prefill end.
* SGLANG_PRISM_REPLAN_MIN_EVIDENCE_TOKENS=N (exclusive with the above): no job while the new evidence a job
  would use, decode tokens + W_PREFILL x prefill tokens since the last job (the weighting of estimate_freq),
  is below N.  A long prompt starts a job at its own prefill end; a tiny warm-up request still starts nothing.
* SGLANG_PRISM_REPLAN_FILL_AT_LOAD=1: the prior-only load-time fill runs when the last layer registers.
* SGLANG_PRISM_REPLAN_ASYNC_APPLY=1: a layer's new arena content is built in a scratch buffer on a side
  stream (H2D of the staged blocks + D2D of the kept ones), overlapping a decode step; at the next step
  boundary the flip (scratch -> arena copy, row_off / k_index, score-table poison / restore) is enqueued
  on the decode stream after an event wait.  No device-wide sync; the host waits only for the previous
  step (an event) when it must write kt's host-side score tables.
* SGLANG_PRISM_REPLAN_PREFILL_VRAM=1: prefill (grouped, M > 1) computes the experts whose host rows of all
  three projections are all in the delta tier from VRAM: the delta tier runs with a grouping restricted to
  them, the warm tier (and the cold GPU view) with a grouping that excludes them.  When kt computes cold on
  the CPU (prefill M < SGLANG_PRISM_COLD_GPU_MIN_M, default 1536) only experts without cold rows qualify: kt's
  expert mask does not skip anything on the partial path in this kt build.  Same mechanism as the cold hybrid split (masked experts get no tiles; zero-initialized
  partials), no kernel change.  Not bit-identical for those experts' pairs (one bf16-rounded delta partial
  instead of warm + cold partials, ~1 ulp of the partial scale); every other pair is.  See prefill_plan().
* SGLANG_PRISM_REPLAN_GATE=skip|shrink: a job runs (or keeps only the regions) whose predicted gain,
  planner objective delta x expected decode tokens, covers the measured apply cost.

Reset (between requests)
------------------------
``reset()`` returns to the just-loaded state without a restart, for benchmarks of independent requests
(PrismRuntime.reset_state, server endpoint POST /prism/reset; main thread, no request running).  A job in
flight is taken out of the way first (quiesce: a staging thread is waited for, then the job is dropped; a
default apply stopped between layers leaves every layer consistent, an async build that was not switched only
wrote scratch buffers).  The delta content then returns to what the load-time fill left (mark_load_state)
through a normal apply toward that target, so only the diff moves and an apply failure is fatal as always;
its cold-tier adds are read from the selected cold source like a job's (kt's slab or the checkpoint; the reset
row carries cold_source / cold_bytes / from_cold_slab like a job row; the source is not re-chosen); row_off / k_index, poison, skip masks, kt mask, prefill-VRAM sets follow from the content as after any apply,
and arena slots past the content are zeroed like a fresh arena.  The routing counters, _last_prefill, the token
EMA, backoff, deferred count, pending turn and the job counter return to their post-load values.  The stats log
gets one row with "kind": "reset"; later job rows carry "reset_epoch".  status() keeps lifetime counts of
applied / gated / failed jobs; "jobs_deferred" counts since the load or the last reset.

Configuration and failures
--------------------------
Every knob is read in runtime/config.py (ReplanSettings) and passed in; this module reads no environment.
``TurnReplanner.status()`` reports enabled / disabled (with the reason), the load-time fill result, jobs
applied / gated out / deferred / failed and the last error; ``PrismRuntime.replan_status()`` returns it.
* A failure inside an apply (restore, copy, row_off / k_index rewrite, poison, skip masks) is fatal in every
  mode: the layer could be left with data and masks that disagree (rows computed twice or not at all), so
  the server stops (runtime/flag_monitor.terminate_server, one CRITICAL line).
* Any other failure (a job's solve / staging, the step hook, the load-time fill) logs one WARNING; a failed
  job is dropped (nothing was applied), a hook failure turns re-plan off.  SGLANG_PRISM_REPLAN_STRICT=1
  stops the server on any of these too (and on a fallback from the async to the default apply).
* The decode hook is registered through DecodeCudaGraphRunner's pre-replay callback list; if that is not
  possible start-up fails (install_decode_hook).
* With decode CUDA graphs disabled (eager decode) that hook never fires, so start-up turns re-plan off with
  one WARNING and the reason in status() (disable_at_startup); SGLANG_PRISM_REPLAN_STRICT=1 stops the server.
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

from sglang.srt.layers.moe.prism.runtime.config import (  # noqa: F401  (ReplanOpts etc. re-exported)
    APPLY_COST_ASYNC,
    APPLY_COST_SYNC,
    ReplanOpts,
    ReplanSettings,
    parse_cpus,
)

logger = logging.getLogger(__name__)

PROJS = ("gate", "up", "down")
# Delta-tier unit: 32 consecutive K rows of one (layer, expert, proj).  The MXFP4 store has one E8M0 scale
# row per 32 K rows (scales [K/32, N]), so a block carries exactly one scale row; the loader also gathers
# whole 32-row blocks into the static tiers, so a block's rows are contiguous there (see _block_rows).
BLK = 32
CODE_ROWS = BLK // 2      # mxfp4 codes rows per block (two k per byte row)
# kt threshold floor.  kt keeps a pair when max(e, 0) >= thr^2, so a NaN-poisoned pair (energy -> 0) is
# skipped only if thr > 0; zero thresholds are raised to this at registration (and, with the threshold
# controller, at every rewrite of the tables).  Its square, 1e-36, is still a normal fp32, so only
# exact-zero energies are affected (see register_layer).
THR_FLOOR = 1e-18
# Routing-frequency floor of the re-solve (about 1/32768, the same in scale() and solve()): an expert the
# session has not routed keeps a small positive weight, so its regions' objective is scaled down, not to
# exactly zero, and the Lagrangian pick between such regions stays ordered by their per-call cost.
F_FLOOR = 3.052e-05
# Bytes per weight in the MXFP4 store: a 4-bit code (0.5 B) + one E8M0 scale byte per 32 weights = 17/32.
MXFP4_BYTES_PER_WEIGHT = 0.53125
# Async apply: H2D landing buffer of cap / LANDING_DIV blocks per projection (a layer's new blocks go
# through it in chunks); its bytes come out of the delta budget.
LANDING_DIV = 8


# ── solver (planner objective, incremental) ──────────────────────────────────
class IncSolver:
    """Vectorized re-solve over the planner's dumped v4 Pareto sets.  lat_c(f) = lat_c * f / f_prior.

    scan_ns_per_kb: scan cost of a promoted row its static tier still scans (runtime/config.py,
    SGLANG_PRISM_REPLAN_SCAN_NS_PER_KB; the default 2.0 is one machine's measurement)."""

    def __init__(self, asset, scan_ns_per_kb: float = 2.0):
        a = asset
        self.lat0 = a["lat"].astype(np.float64)   # the planner's per-config objective, never modified
        self.lat = self.lat0                      # lat0 + scan term once set_base ran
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
        # region is hot -- then the expert leaves the warm path (dummy id; the kt expert mask would do the same
        # for cold with SGLANG_PRISM_REPLAN_KT_SKIP=1, which kt honours on the decode path).  Masked rows
        # keep about scan_ns_per_kb ns per dense KB.  Charge it per config so that 90% -> 100% hot is worth
        # what it saves: lat += f_prior * SCAN * bytes(promoted rows), zero for an all-hot config.
        self.hh_base = None
        self.scan_ns_per_kb = float(scan_ns_per_kb)

    def set_base(self, base_hot_rows: np.ndarray, kdim: np.ndarray, ncols: np.ndarray):
        """base_hot_rows [R], kdim [R] (K of the region), ncols [R]: lat = lat0 + the scan term of every config.
        Idempotent: always derived from the unmodified lat0, so a second call replaces the term."""
        self.hh_base = base_hot_rows
        prom = np.maximum(self.hh - base_hot_rows[self.reg], 0)
        full = self.hh >= kdim[self.reg]
        kb = prom * ncols[self.reg] * MXFP4_BYTES_PER_WEIGHT / 1024.0
        f = self.f_old[self.rl, self.re][self.reg]
        self.lat = self.lat0 + np.where(full, 0.0, f * self.scan_ns_per_kb * kb)
        self._curve = None                        # region curves are built from lat
        assert np.all(np.diff(self.reg) >= 0)

    def _pick(self, lat, lam):
        score = lat + lam * self.pers
        mn = np.minimum.reduceat(score, self.start)
        # ties within relative 1e-12 / absolute 1e-9 ns of the region minimum: the cheapest one (in VRAM) wins
        hit = np.nonzero(score <= mn[self.reg] * (1 + 1e-12) + 1e-9)[0]
        order = np.lexsort((self.pers[hit], self.reg[hit]))
        c = hit[order]
        first = np.ones(c.size, bool)
        first[1:] = self.reg[c][1:] != self.reg[c][:-1]
        idx = np.full(self.R, -1, np.int64)
        idx[self.reg[c[first]]] = c[first]
        return idx

    def scale(self, f_new: np.ndarray, f_floor: float = F_FLOOR) -> np.ndarray:
        """[R] per-region factor f_new / f_prior of the objective (same floor as solve)."""
        return np.maximum(f_new[self.rl, self.re], f_floor) / self.f_old[self.rl, self.re]

    def _curves(self):
        """Per region, lat as a function of hot rows: min lat over the region's configs with hh <= h
        (prefix minimum in hh order).  Built once, lazily (the gate is the only user)."""
        c = getattr(self, "_curve", None)
        if c is not None:
            return c
        o = np.lexsort((self.hh, self.reg))
        r_s, h_s, l_s = self.reg[o], self.hh[o], self.lat[o].copy()
        pos = np.arange(r_s.size) - self.start[r_s]
        for k in range(1, int(pos.max(initial=0)) + 1):
            m = np.nonzero(pos == k)[0]
            l_s[m] = np.minimum(l_s[m], l_s[m - 1])
        span = int(self.hh.max(initial=0)) + 1
        self._curve = (r_s * span + h_s, r_s, l_s, self.lat[o][self.start], span)
        return self._curve

    def region_lat(self, hot_rows: np.ndarray, s: np.ndarray) -> np.ndarray:
        """[R] objective (ns per token) of each region holding `hot_rows` hot rows, routing scaled by s.
        Below the region's smallest config: that config's lat (the base never holds fewer hot rows)."""
        key, r_s, l_s, l_min, span = self._curves()
        R = np.arange(self.R)
        j = np.searchsorted(key, R * span + np.minimum(hot_rows, span - 1), side="right") - 1
        ok = (j >= 0) & (r_s[np.maximum(j, 0)] == R)
        return np.where(ok, l_s[np.maximum(j, 0)], l_min) * s

    def solve(self, f_new: np.ndarray, f_floor: float = F_FLOOR, iters: int = 50):
        """Lagrangian pick under the VRAM budget: bisection on the multiplier (50 halvings of the bracket)."""
        s = self.scale(f_new, f_floor)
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
    """Session routing frequency (sum = top_k per layer): calibration prior worth n0 tokens + decode + prefill
    (a prefill token weighs w_prefill decode tokens)."""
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

    def _header(self, fn):
        if fn not in self._hdr:
            with open(self._os.path.join(self.r.dir, fn), "rb") as fh:
                n = self._struct.unpack("<Q", fh.read(8))[0]
                self._hdr[fn] = (8 + n, json.loads(fh.read(n)))
        return self._hdr[fn]

    def _tensor(self, name, mmap=True):
        fn = self.r.weight_map[name]
        base, hdr = self._header(fn)
        if mmap and fn not in self._mm:
            with open(self._os.path.join(self.r.dir, fn), "rb") as fh:
                self._mm[fn] = self._mmap.mmap(fh.fileno(), 0, access=self._mmap.ACCESS_READ)
        meta = hdr[name]
        a, b = meta["data_offsets"]
        return meta, base + a, b - a

    # ── light path (SGLANG_PRISM_REPLAN_STAGE_LIGHT): pread + numpy, one thread, no torch CPU kernels ──
    def _fd(self, name):
        fn = self.r.weight_map[name]
        fds = self.__dict__.setdefault("_fds", {})
        if fn not in fds:
            fds[fn] = self._os.open(self._os.path.join(self.r.dir, fn), self._os.O_RDONLY)
        return fds[fn]

    def _pread(self, name, slot):
        """Whole tensor `name` -> a reused numpy bounce buffer (os.preadv releases the GIL; one sequential
        read per tensor instead of page faults spread over the mapping)."""
        meta, off, n = self._tensor(name, mmap=False)
        bufs = self.__dict__.setdefault("_bounce", {})
        buf = bufs.get(slot)
        if buf is None or buf.size < n:
            buf = bufs[slot] = np.empty(max(n, 1 << 20), np.uint8)
        fd, got = self._fd(name), 0
        mv = memoryview(buf)
        while got < n:
            k = self._os.preadv(fd, [mv[got:n]], off + got)
            if k <= 0:
                raise OSError(f"short read of {name}: {got}/{n} bytes")
            got += k
        return meta, buf[:n]

    def prefetch(self, layer: int, e: int, p: str) -> None:
        """POSIX_FADV_WILLNEED on the codes tensor of (layer, e, p): async kernel readahead."""
        from sglang.srt.layers.moe.prism.checkpoint_reader import _CKPT_W

        name = self.r.name_fmt.format(l=layer, e=e, w=_CKPT_W[p], kind="weight")
        try:
            _, off, n = self._tensor(name, mmap=False)
            self._os.posix_fadvise(self._fd(name), off, n, self._os.POSIX_FADV_WILLNEED)
        except (OSError, AttributeError, KeyError):
            pass

    def blocks_np(self, layer: int, e: int, p: str, blks):
        """Same bytes as blocks(), as numpy arrays: codes [nb, 16, N] u8, scales [nb, 1, N] u8, or None if the
        scales are not byte-coded (old fp32 exports: the caller falls back to blocks())."""
        from sglang.srt.layers.moe.prism.checkpoint_reader import _CKPT_W

        nf = self.r.name_fmt
        sn = nf.format(l=layer, e=e, w=_CKPT_W[p], kind="scale")
        sm, sb = self._pread(sn, "scale")
        if sm["dtype"] not in ("F8_E8M0", "U8", "I8"):
            return None
        Ns, K32 = sm["shape"]
        scales = sb.reshape(Ns, K32)
        wm, wb = self._pread(nf.format(l=layer, e=e, w=_CKPT_W[p], kind="weight"), "codes")
        N, K2 = wm["shape"]
        b = np.asarray(blks, np.int64)
        c = wb.reshape(N, K2 // CODE_ROWS, CODE_ROWS)[:, b, :].transpose(1, 2, 0)    # [nb, 16, N]
        sc = scales[:, b].T[:, None, :]                                              # [nb, 1, N]
        return c, sc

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
    gate: Optional[dict] = None                    # benefit gate decision (SGLANG_PRISM_REPLAN_GATE)
    skipped: bool = False                          # gated out: nothing to apply
    cold_source: str = "file"                      # where cold-tier adds were read: slab | file
    cold_bytes: int = 0                            # staged bytes of cold-tier adds (either source)
    n_from_slab: int = 0                           # cold-tier adds read from kt's cold slab
    done: threading.Event = field(default_factory=threading.Event)


class ReplanFatal(RuntimeError):
    """An apply failed midway; the server has been told to stop (on_fatal).  Callers only unwind."""


class TurnReplanner:
    """n0: weight of the calibration prior in the routing estimate, in tokens.  settings: every other knob
    (runtime/config.py ReplanSettings; None = the defaults).  on_fatal(message): the fail-stop action
    (default runtime/flag_monitor.terminate_server; tests inject one that returns)."""

    def __init__(self, asset_path: str, ckpt_dir: str, device, *, budget_bytes: float,
                 num_layers: int, num_experts: int, top_k: int, hidden: int, inter: int,
                 n0: float = 512.0, log_path: Optional[str] = None, fmt=None, enabled: bool = True,
                 max_stage_blocks: int = 40000, settings: Optional[ReplanSettings] = None, on_fatal=None):
        import dataclasses

        settings = ReplanSettings() if settings is None else settings
        self.settings = settings
        if on_fatal is None:
            from sglang.srt.layers.moe.prism.runtime.flag_monitor import terminate_server as on_fatal
        self.on_fatal = on_fatal
        self.strict = bool(settings.strict)
        # observable state (status())
        self.disabled_reason: Optional[str] = None
        self.load_fill = "pending"         # pending | ok | failed
        self.jobs_applied = 0              # fully applied jobs (the load-time fill included)
        self.jobs_gated = 0                # gated out by SGLANG_PRISM_REPLAN_GATE (nothing moved)
        self.jobs_failed = 0               # solve / staging failed; nothing applied
        self.last_error: Optional[str] = None
        self.hook_installed = False
        self.async_fallback: Optional[str] = None
        # reset() (between requests): the delta content and job counter right after the load-time fill
        self._load_content: Optional[dict] = None     # (l, p) -> [(e, blk)]; None = no fill applied yet
        self._seq_at_load = 0
        self.n_resets = 0
        self.last_reset: Optional[dict] = None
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
        self.solver = IncSolver(a, scan_ns_per_kb=settings.scan_ns_per_kb)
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
        # cold-tier source (SGLANG_PRISM_REPLAN_COLD_SOURCE): kt's slabs are registered per layer, the choice
        # is made once every layer is registered (_select_cold_source); until then and on fallback: the file
        self.cold_source = "file"
        self.cold_source_reason: Optional[str] = None
        self._cold_selected = False
        self._cold_slab_error: Optional[str] = None
        self.cold_reader = None
        if settings.cold_source != "file":
            from sglang.srt.layers.moe.prism.cold_slab_reader import ColdSlabReader

            self.cold_reader = ColdSlabReader(
                {"gate": inter, "up": inter, "down": hidden}, {"gate": hidden, "up": hidden, "down": inter},
                num_experts)
        self.max_stage_blocks = int(max_stage_blocks)
        # per-(layer, proj) capacity: equal bytes per layer, split evenly over the three projections
        blk_bytes = {p: CODE_ROWS * self.N[p] + self.N[p] for p in PROJS}
        # ASYNC_APPLY needs an H2D landing buffer of LANDING_DIV-th of a (layer, proj) arena per projection; it is
        # taken out of the delta budget, so the VRAM total stays what SGLANG_PRISM_REPLAN_GB says (for example
        # 8.3 GiB over 43 layers: ~25 MB, 0.3% of the delta tier).
        if settings.opts.async_apply:
            budget_bytes = budget_bytes * (1.0 - 1.0 / (LANDING_DIV * num_layers))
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
        # bounded migration per job (MB of H2D; the load-time fill is unbounded) and, for the default apply,
        # layers switched per decode step (bounds the per-step stall; 0 = all layers in one step)
        self.max_job_bytes = float(settings.max_job_mb) * 2 ** 20
        self.layers_per_step = int(settings.layers_per_step)
        self.w_prefill = float(settings.w_prefill)       # prefill token weight in the routing estimate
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
        # ── overhead controls (ReplanOpts; all off by default) ──
        self.opts = dataclasses.replace(settings.opts)    # own copy: an async fallback edits it
        self._rid = np.zeros((self.L, self.E, 3), np.int64)       # region id of (layer, expert, proj)
        self._rid[self.solver.rl, self.solver.re, self.solver.rp] = np.arange(self.solver.R)
        self._base_hot = bh
        self._min_tokens_now = self.opts.min_decode_tokens
        self._last_job_dtok = 0.0
        self._tok_ema = float(self.opts.horizon_init)    # EMA (weight 1/2) of decode tokens between jobs
        self._last_job_start_tok = None
        self.n_deferred = 0
        self._stage_buf = None             # persistent pinned staging (light mode)
        self._stage_free = None            # event: the last job's H2D reads of the staging are done
        cuda = self.device.type == "cuda"
        if self.opts.stage_light:
            # one spare block per projection (a key with no adds still gets a 1-block view) + 64 B alignment
            # of the 6 views (codes + scales x 3 projections)
            slack = 3 * (max(blk_bytes.values()) + 64) + 6 * 64
            try:
                self._stage_buf = torch.empty(int(self.max_job_bytes) + slack, dtype=torch.uint8, pin_memory=cuda)
            except RuntimeError as err:          # no pinned memory: per-job staging tensors (old path)
                logger.warning("[prism] turn re-plan: persistent pinned staging unavailable (%s); light reads "
                               "go to per-job buffers", err)
        self._side = None
        self._landing = None
        self._last_flip_ev = None
        self._warm_orig: dict = {}
        # threshold controller (thr_ctrl.py, "With the turn re-plan"): per layer its prom_units table
        self._prom_dev: dict = {}
        if self.opts.async_apply:
            try:
                if not cuda:
                    raise RuntimeError("no CUDA device")
                self._side = torch.cuda.Stream(device=self.device)
                # H2D landing for staged blocks, cap/LANDING_DIV blocks per projection (a layer's new blocks go
                # through it in chunks); its bytes come out of the delta budget (see the cap computation)
                self._landing = {p: (torch.empty(max(1, self.cap[p] // LANDING_DIV), CODE_ROWS, self.N[p],
                                                 dtype=torch.uint8, device=self.device),
                                     torch.empty(max(1, self.cap[p] // LANDING_DIV), 1, self.N[p],
                                                 dtype=torch.uint8, device=self.device))
                                 for p in PROJS}
            except RuntimeError as err:          # torch.cuda.OutOfMemoryError is a RuntimeError
                self._async_fallback(f"setup: {err}")
        self._pv_host: dict = {}           # PREFILL_VRAM: fully promoted experts per layer (host / device masks)
        self._pv_keep: dict = {}
        self._pv_s: dict = {}
        self._pv_nocold: dict = {}         # experts without cold rows (the only ones that can move when kt runs cold)
        self._kt_decode_skip = bool(settings.kt_skip)
        if self.opts != ReplanOpts():
            logger.info("[prism] turn re-plan overhead controls: %s", self.opts)
        logger.info("[prism] turn re-plan: delta tier %.2f GB, cap blocks/layer gate %d up %d down %d, n0 %g",
                    budget_bytes / 1e9, self.cap["gate"], self.cap["up"], self.cap["down"], self.n0)

    # ── registration (load time) ──────────────────────────────────────────────
    def register_layer(self, layer: int, tiers, cold_backend, thr_state=None) -> None:
        """thr_state: the layer's thr_ctrl.LayerThresholdState when the threshold controller is on; see
        "Threshold controller" above."""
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
            self._register_cold_slabs(layer, cold_backend, pj)
        # whole-expert skip (decode): warm runners that accept a dummy expert id E with no rows,
        # per-phase skip vectors, and a kt expert mask (pinned u8 [E]; set = kt skips that expert)
        import dataclasses
        from sglang.srt.layers.moe.prism.tiers import LayerTiers

        spec_proj = {"gate_spec": Proj.GATE, "up_spec": Proj.UP, "spec": Proj.DOWN}

        def ext_thr(name, v):
            # The dummy id E reads threshold row E.  Without a controller a private copy with that row is
            # fine (the table never changes); with one it must be the controller's live table, which has
            # row E (thr_ctrl.LayerThresholdState) -- a copy would freeze the warm masks at calib * 1.
            if thr_state is None:
                return torch.cat([v.thr, v.thr[-1:]], 0)
            live = thr_state.device_table(spec_proj[name])
            if v.thr.data_ptr() != live.data_ptr():
                raise RuntimeError(f"turn re-plan L{layer}: warm {spec_proj[name].value} masks do not read the "
                                   f"threshold controller's live table")
            return thr_state.device_table_ext(spec_proj[name])

        def ext(obj):
            kw = {}
            for f_ in dataclasses.fields(obj):
                v = getattr(obj, f_.name)
                if f_.name in ("gate", "up", "shard"):
                    kw[f_.name] = dataclasses.replace(v, row_off=torch.cat([v.row_off, v.row_off[-1:]]))
                elif f_.name in ("gate_spec", "up_spec", "spec") and v is not None:
                    kw[f_.name] = dataclasses.replace(v, thr=ext_thr(f_.name, v))
            return dataclasses.replace(obj, **kw)
        gu = dict(tiers.gateup); dn = dict(tiers.down)
        if Tier.WARM in gu:
            gu[Tier.WARM] = ext(gu[Tier.WARM])
        if Tier.WARM in dn:
            dn[Tier.WARM] = ext(dn[Tier.WARM])
        self._dtiers[layer] = LayerTiers(gateup=gu, down=dn)
        self._wskip[layer] = (torch.zeros(self.E, dtype=torch.bool, device=dev), torch.zeros(self.E, dtype=torch.bool, device=dev))
        if self.opts.prefill_vram:
            self._pv_host[layer] = np.zeros(self.E, bool)
            nocold = np.ones(self.E, bool)
            for p in PROJS:
                nocold &= ~(self.base_tier[p][layer] == 2).any(-1)
            self._pv_nocold[layer] = nocold
            self._pv_keep[layer] = torch.ones(self.E, dtype=torch.bool, device=dev)
            self._pv_s[layer] = torch.zeros(self.E, dtype=torch.bool, device=dev)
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
        # SGLANG_PRISM_REPLAN_KT_SKIP (default off): kt's per-expert mask takes a fully promoted expert off kt's
        # decode path (no tiles, nothing counted; test_turn_replan_thr_ctrl_skip_gpu.py checks it).
        kt_skip = self._kt_decode_skip        # with PREFILL_VRAM the mask may exist for prefill only
        if (kt_skip or self.opts.prefill_vram) and cold_backend is not None and hasattr(cold_backend, "set_layer_gpu_experts_mask"):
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
        if thr_state is not None:
            if cold_backend is not None:
                # kt must read the controller's host tables, and every controller rewrite of them must keep
                # the floor: the step kernel writes max(calib * alpha, THR_FLOOR) (thr_ctrl.attach_replan).
                kt_thr = cold_backend.live_thr_tables(layer)
                host = thr_state.host_tables()
                for p in PROJS:
                    if kt_thr.get(p) is None or kt_thr[p].data_ptr() != host[pj[p]].data_ptr():
                        raise RuntimeError(f"turn re-plan L{layer}: kt's {p} thresholds are not the threshold "
                                           f"controller's live host table")
            self._prom_dev[layer] = thr_state.attach_replan(THR_FLOOR if cold_backend is not None else 0.0)
        if self.opts.async_apply:
            # original warm score weights on the host: the async flip restores them without a D2H read
            for p in PROJS:
                if wa[p] is not None:
                    self._warm_orig[(layer, p)] = wa[p].detach().cpu().numpy().copy()
        if len(self.arenas) >= self.L:
            self._select_cold_source()           # every layer registered: slab or file (before any fill)
        if self.opts.fill_at_load and self.enabled and not self._initialized and len(self.arenas) >= self.L:
            # every layer is registered: do the prior-only fill now (load time) instead of on the first request
            logger.info("[prism] turn re-plan: load-time fill at registration of the last layer")
            self._initial_fill()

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

    # ── benefit gate (SGLANG_PRISM_REPLAN_GATE) ───────────────────────────────
    def hot_rows_of(self, content: dict) -> np.ndarray:
        """[R] hot rows per region: base hot rows + 32 per delta-tier block of that region."""
        h = self._base_hot.copy()
        for (l, p), lst in content.items():
            if lst:
                es = np.fromiter((e for e, _ in lst), np.int64, len(lst))
                np.add.at(h, self._rid[l, es, PROJS.index(p)], BLK)
        return h

    def gate_horizon(self, d_tok: float) -> float:
        """Expected decode tokens the job's placement serves: 'next' = EMA of decode tokens between jobs;
        'session' = max(that, decode tokens so far) (a session that has run t tokens is expected to run
        about t more; the moved blocks stay until a later plan evicts them)."""
        t = self._tok_ema
        return t if self.opts.horizon == "next" else max(t, d_tok)

    def apply_gate(self, job, f, cur, desired, target, adds, removes, d_tok):
        """Decide whether (or which part of) a job is worth its migration.  benefit = objective delta
        (ns/token, region curves of the planner's own objective) x horizon tokens; cost = fix + per_gb * GB.
        skip: all or nothing.  shrink: keep the adds of the regions whose own benefit covers their bytes,
        then the job as a whole must still pay the fixed cost.  Returns (target, adds, removes)."""
        s = self.solver.scale(f)
        lat_cur = self.solver.region_lat(self.hot_rows_of(cur), s)
        lat_tgt = self.solver.region_lat(self.hot_rows_of(target), s)
        horizon = self.gate_horizon(d_tok)
        fix, per_gb = self.opts.apply_cost
        nbytes = sum(len(v) * self.blk_bytes[k[1]] for k, v in adds.items())
        gain_ns = float((lat_cur - lat_tgt).sum())
        info = {"mode": self.opts.gate, "gain_us_per_tok": round(gain_ns / 1e3, 2), "horizon_tok": round(horizon, 1),
                "benefit_s": round(gain_ns * 1e-9 * horizon, 4),
                "cost_s": round(fix + per_gb * nbytes / 2 ** 30, 4), "bytes_in": int(nbytes)}
        if self.opts.gate == "shrink" and nbytes:
            g_r = lat_cur - lat_tgt
            by_r = np.zeros(self.solver.R)
            for (l, p), lst in adds.items():
                if lst:
                    es = np.fromiter((e for e, _ in lst), np.int64, len(lst))
                    np.add.at(by_r, self._rid[l, es, PROJS.index(p)], self.blk_bytes[p])
            ok = g_r * 1e-9 * horizon >= per_gb * by_r / 2 ** 30
            keep = {k: [eb for eb in v if ok[self._rid[k[0], eb[0], PROJS.index(k[1])]]] for k, v in adds.items()}
            if sum(len(v) for v in keep.values()) < sum(len(v) for v in adds.values()):
                adds = keep
                target, removes = {}, {}
                for key, D in desired.items():
                    l, p = key
                    C = set(cur.get(key, [])); A = adds.get(key, [])
                    need = len(C) + len(A) - self.cap[p]
                    R_ = []
                    if need > 0:
                        vals = self._last_vals[p]
                        R_ = sorted(C - set(D), key=lambda eb: float(vals[l, eb[0], eb[1]]))[:need]
                    target[key] = sorted((C - set(R_)) | set(A)); adds[key] = sorted(A); removes[key] = sorted(R_)
                lat_tgt = self.solver.region_lat(self.hot_rows_of(target), s)
                gain_ns = float((lat_cur - lat_tgt).sum())
                nbytes = sum(len(v) * self.blk_bytes[k[1]] for k, v in adds.items())
                info.update(shrunk=True, gain_us_per_tok=round(gain_ns / 1e3, 2), bytes_in=int(nbytes),
                            benefit_s=round(gain_ns * 1e-9 * horizon, 4), cost_s=round(fix + per_gb * nbytes / 2 ** 30, 4))
        run = nbytes > 0 and gain_ns * 1e-9 * horizon >= fix + per_gb * nbytes / 2 ** 30
        info["run"] = bool(run)
        job.gate = info
        if not run:
            job.skipped = True
            target = {k: list(cur.get(k, [])) for k in desired}
            adds = {k: [] for k in desired}
            removes = {k: [] for k in desired}
        return target, adds, removes

    def _thread_setup(self):
        """Staging thread placement (SGLANG_PRISM_REPLAN_STAGE_CPUS / _STAGE_NICE); only ever this thread."""
        if self.opts.stage_cpus:
            try:
                os.sched_setaffinity(0, self.opts.stage_cpus)
            except (OSError, AttributeError) as err:
                logger.warning("[prism] turn re-plan: staging affinity %s failed: %s", self.opts.stage_cpus, err)
        if self.opts.stage_nice:
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), int(self.opts.stage_nice))
            except (OSError, AttributeError) as err:
                logger.warning("[prism] turn re-plan: staging nice %d failed: %s", self.opts.stage_nice, err)

    def _staging_views(self, nstage, light):
        """{p: (codes [n,16,N], scales [n,1,N])} pinned: views of the persistent buffer (light) or new tensors."""
        pin = self.device.type == "cuda"
        out = {}
        if light:
            buf, off = self._stage_buf, 0
            for p in PROJS:
                n = max(nstage[p], 1)
                nc, ns = n * CODE_ROWS * self.N[p], n * self.N[p]
                c = buf[off: off + nc].view(n, CODE_ROWS, self.N[p]); off = (off + nc + 63) // 64 * 64
                s = buf[off: off + ns].view(n, 1, self.N[p]); off = (off + ns + 63) // 64 * 64
                out[p] = (c, s)
            return out
        for p in PROJS:
            n = nstage[p]
            out[p] = (torch.empty(max(n, 1), CODE_ROWS, self.N[p], dtype=torch.uint8, pin_memory=pin),
                      torch.empty(max(n, 1), 1, self.N[p], dtype=torch.uint8, pin_memory=pin))
        return out

    def _stage_need(self, nstage) -> int:
        return sum((max(nstage[p], 1) * CODE_ROWS * self.N[p] + 63) // 64 * 64 +
                   (max(nstage[p], 1) * self.N[p] + 63) // 64 * 64 for p in PROJS)

    def _evidence_short(self, dc, pc_cum) -> Optional[str]:
        """The evidence gate: None = solve now, else why the job is deferred.  New evidence since the last job:
        d_new decode tokens (the decode counts are cumulative) and p_new prefill tokens (cumulative prefill counts
        minus _last_prefill, exactly the prefill the job would use).  MIN_DECODE_TOKENS (raised by the backoff)
        needs d_new; MIN_EVIDENCE_TOKENS needs d_new + w_prefill * p_new, the weight these tokens get in
        estimate_freq, so a long prompt can start a job at its prefill end."""
        d_new = dc[0].sum() / self.top_k - self._last_job_dtok
        if self._min_tokens_now > 0 and d_new < self._min_tokens_now:
            return f"{int(d_new)} new decode tokens < {self._min_tokens_now}"
        need = self.opts.min_evidence_tokens
        if need > 0:
            last = self._last_prefill
            p_new = (pc_cum[0] if last is None else np.maximum(pc_cum[0] - last[0], 0)).sum() / self.top_k
            ev = d_new + self.w_prefill * p_new
            if ev < need:
                return (f"new evidence {ev:.0f} tokens ({int(d_new)} decode + {self.w_prefill:g} x {int(p_new)} "
                        f"prefill) < {need}")
        return None

    def start_job(self, sync: bool = False, prior_only: bool = False) -> Optional[Job]:
        """Solve + diff + stage on a CPU thread (sync: on the caller).  Returns None when the evidence
        gate (SGLANG_PRISM_REPLAN_MIN_DECODE_TOKENS / _MIN_EVIDENCE_TOKENS) defers the solve to a later turn."""
        if prior_only or self.recorder is None:
            dc = np.zeros((self.L, self.E)); pc_cum = None
        else:
            dc, pc_cum = self._counts()
            why = self._evidence_short(dc, pc_cum)
            if why is not None:
                # too little new routing evidence (e.g. the 3-token warm-up request): no job; the decode and
                # prefill counts keep accumulating into the next one (_last_prefill is left as is)
                self.n_deferred += 1
                logger.info("[prism] turn re-plan deferred: %s", why)
                return None
        self._select_cold_source()
        self._seq += 1
        job = Job(seq=self._seq, t_start=time.perf_counter(), cold_source=self.cold_source)
        if pc_cum is None:
            pc = np.zeros((self.L, self.E))
        else:
            # past decode (all turns) + this turn's prefill only (the prefill counters are cumulative)
            last = self._last_prefill if self._last_prefill is not None else np.zeros_like(pc_cum)
            pc = np.maximum(pc_cum - last, 0)
            self._last_prefill = pc_cum
        d_tok = dc[0].sum() / self.top_k
        p_tok = pc[0].sum() / self.top_k
        job.tokens = int(d_tok)
        if not prior_only:
            if self._last_job_start_tok is not None and d_tok > self._last_job_start_tok:
                self._tok_ema = 0.5 * self._tok_ema + 0.5 * (d_tok - self._last_job_start_tok)   # EMA weight 1/2
            self._last_job_start_tok = d_tok
            self._last_job_dtok = d_tok
        cur = {key: list(a.content) for key, a in
               (((l, p), self.arenas[l][p]) for l in self.arenas for p in PROJS)}
        max_bytes = None if prior_only else self.max_job_bytes
        in_thread = not sync

        def work():
            try:
                if in_thread:
                    self._thread_setup()
                t0 = time.perf_counter()
                f = estimate_freq(self.prior, self.n0, dc, d_tok, pc, p_tok, self.top_k, w_prefill=self.w_prefill)
                desired, lat, vals = self.plan_target(f)
                self._last_vals = vals
                job.pred_lat_us = lat / 1e3
                target, adds, removes = self.diff_capped(desired, cur, vals, max_bytes)
                if self.opts.gate != "off" and not prior_only:
                    target, adds, removes = self.apply_gate(job, f, cur, desired, target, adds, removes, d_tok)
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
                light = (self.opts.stage_light and not prior_only and self._stage_buf is not None
                         and self._stage_need(nstage) <= self._stage_buf.numel())
                if light and self._stage_free is not None:
                    self._stage_free.synchronize()     # the previous job's H2D reads of the buffer are done
                job.staged = self._staging_views(nstage, light)
                if light:
                    self._stage_light(job)
                else:
                    self._stage_torch(job)
                job.stage_s = time.perf_counter() - t1
                job.stage_mode = "light" if light else "torch"
                job.cold_bytes = self._cold_bytes(job)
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

    def _warm_part(self, l, p, lst):
        """Split adds of (l, p) into warm-store hits (sel mask, warm block index) and the rest."""
        wrows = self._rowmap.get((l, p, 1))
        arr = np.array(lst, np.int64)
        sel = (self.base_tier[p][l, arr[:, 0], arr[:, 1]] == 1)
        if wrows is not None:
            sel &= wrows[arr[:, 0], arr[:, 1]] >= 0
        blk = wrows[arr[sel, 0], arr[sel, 1]] // BLK if (wrows is not None and sel.any()) else np.zeros(0, np.int64)
        return arr, sel, blk

    def _stage_torch(self, job):
        """Original staging: torch index ops (warm store) + BlockReader.blocks (mmap + torch)."""
        for (l, p), lst in job.adds.items():
            ws = self._warm_store.get(l, {}).get(p)
            if ws is not None and lst:
                # warm rows already sit in pinned host memory in the GPU format: one gather per key
                arr, sel, blk = self._warm_part(l, p, lst)
                if sel.any():
                    js = torch.as_tensor(arr[sel, 2])
                    bt = torch.as_tensor(blk)
                    job.staged[p][0][js] = ws[0].view(-1, CODE_ROWS, ws[0].shape[1])[bt]
                    job.staged[p][1][js] = ws[1].view(-1, 1, ws[1].shape[1])[bt]
                    job.n_from_warm += int(sel.sum())
                lst = [t for t, s_ in zip(lst, sel) if not s_]
            lst = self._stage_from_slab(job, l, p, lst)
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

    def _stage_light(self, job):
        """Light staging: numpy only (single thread, GIL released in the copies), checkpoint tensors read
        with one pread each, kernel readahead requested for the rest of the key before reading."""
        reader = self.reader
        for (l, p), lst in job.adds.items():
            if not lst:
                continue
            dst_c, dst_s = job.staged[p][0].numpy(), job.staged[p][1].numpy()
            ws = self._warm_store.get(l, {}).get(p)
            if ws is not None:
                arr, sel, blk = self._warm_part(l, p, lst)
                if sel.any():
                    wc, wsc = ws[0].numpy(), ws[1].numpy()
                    js = arr[sel, 2]
                    dst_c[js] = wc.reshape(-1, CODE_ROWS, wc.shape[1])[blk]
                    dst_s[js] = wsc.reshape(-1, 1, wsc.shape[1])[blk]
                    job.n_from_warm += int(sel.sum())
                lst = [t for t, s_ in zip(lst, sel) if not s_]
            lst = self._stage_from_slab(job, l, p, lst)
            by_e = {}
            for e, b, j in lst:
                by_e.setdefault(e, []).append((b, j))
            if hasattr(reader, "prefetch"):
                for e in by_e:
                    reader.prefetch(l, e, p)
            for e, bj in by_e.items():
                while self._in_prefill:
                    time.sleep(0.002)
                bl = [b for b, _ in bj]
                js = np.array([j for _, j in bj], np.int64)
                got = reader.blocks_np(l, e, p, bl) if hasattr(reader, "blocks_np") else None
                if got is None:                      # reader without a numpy path / non-byte scales
                    c, s = reader.blocks(l, e, p, bl)
                    c, s = c.numpy(), s.numpy()
                else:
                    c, s = got
                if js.size and js[-1] - js[0] == js.size - 1 and np.all(np.diff(js) == 1):
                    dst_c[js[0]: js[-1] + 1] = c
                    dst_s[js[0]: js[-1] + 1] = s
                else:
                    dst_c[js] = c
                    dst_s[js] = s

    # ── cold source (SGLANG_PRISM_REPLAN_COLD_SOURCE; cold_slab_reader.py) ─────────
    def _cold_bytes(self, job) -> int:
        """Staged bytes of the job's cold-tier adds (either source)."""
        return sum(int((self.base_tier[k[1]][k[0], [e for e, _, _ in v], [b for _, b, _ in v]] == 2).sum())
                   * self.blk_bytes[k[1]] for k, v in job.adds.items() if v)

    def _register_cold_slabs(self, layer, cold_backend, pj) -> None:
        """Register this layer's kt cold slabs with the slab reader; the first failure is kept as the reason
        the slab source cannot be used (decided in _select_cold_source)."""
        if self.cold_reader is None or self._cold_slab_error is not None:
            return
        from sglang.srt.layers.moe.prism.cold_slab_reader import SlabUnavailable

        get = getattr(cold_backend, "replan_cold_slabs", None)
        try:
            if get is None:
                raise SlabUnavailable("the cold backend exposes no slabs (replan_cold_slabs)")
            for p in PROJS:
                self.cold_reader.add(layer, p, get(layer, pj[p]))
        except Exception as err:   # SlabUnavailable, or a kt binding without the expected descriptors
            self._cold_slab_error = str(err) if isinstance(err, SlabUnavailable) else repr(err)

    def _select_cold_source(self) -> None:
        """Once, after every layer registered: kt's cold slab if usable and a bounded self-check (a few
        blocks per layer-proj, slab bytes vs the checkpoint reader) passes, else the checkpoint.  One INFO
        line.  COLD_SOURCE=slab: start-up fails instead of falling back.  A self-check mismatch logs an ERROR
        (and is a strict-mode failure)."""
        if self._cold_selected:
            return
        self._cold_selected = True
        from sglang.srt.layers.moe.prism import cold_slab_reader as csr

        want, cr, why, note = self.settings.cold_source, self.cold_reader, None, ""
        keys = [] if cr is None else [(l, p) for l in sorted(self.arenas) for p in PROJS if cr.covers(l, p)]
        if want == "file":
            why = "SGLANG_PRISM_REPLAN_COLD_SOURCE=file"
        elif self._cold_slab_error is not None:
            why = self._cold_slab_error
        elif not keys:
            why = "no layer has a kt cold slab"
        elif self.reader is None:
            note = "; start-up self-check skipped (no checkpoint reader)"
        else:
            t0 = time.perf_counter()
            samples = csr.check_samples(cr, sorted(self.arenas), PROJS)
            try:
                bad = csr.compare(cr, self.reader, samples)
            except Exception as err:      # e.g. a checkpoint read error: cannot verify
                bad = [(None, repr(err))]
            if bad:
                why = (f"start-up self-check: slab bytes != checkpoint for {len(bad)} of {len(samples)} samples "
                       f"(first: {bad[0]}); kt's cold layout may have changed")
                logger.error("[prism] turn re-plan cold slab %s", why)
                if self.strict and want != "slab":
                    self._stop(f"turn re-plan failure in strict mode: cold slab {why}")
            else:
                nblk = sum(len(s[3]) for s in samples)
                note = (f"; self-check {nblk} blocks over {len(samples)} layer-projs bit-exact in "
                        f"{time.perf_counter() - t0:.2f} s")
        if why is None:
            l0, p0 = keys[0]
            self.cold_source = "slab"
            self.cold_source_reason = f"kt cold slab, nodes (node, n_start, n) {cr.node_layout(l0, p0)}{note}"
            logger.info("[prism] turn re-plan cold source: %s", self.cold_source_reason)
            return
        if want == "slab":
            raise RuntimeError(f"[prism] SGLANG_PRISM_REPLAN_COLD_SOURCE=slab but kt's cold slab cannot be used: {why}")
        self.cold_source, self.cold_source_reason, self.cold_reader = "file", why, None
        logger.info("[prism] turn re-plan cold source: checkpoint (%s)", why)

    def _stage_from_slab(self, job, l, p, lst):
        """Cold-tier adds of (l, p) that kt's slab holds -> job staging (numpy gather, one call per expert);
        returns the other adds.  The staging thread and kt both only read the slab."""
        cr = self.cold_reader
        if cr is None or self.cold_source != "slab" or not lst or not cr.covers(l, p):
            return lst
        arr = np.array(lst, np.int64)
        sel = (self.base_tier[p][l, arr[:, 0], arr[:, 1]] == 2) & (cr.cols(l, p)[arr[:, 0], arr[:, 1]] >= 0)
        if not sel.any():
            return lst
        dst_c, dst_s = job.staged[p][0].numpy(), job.staged[p][1].numpy()
        sub = arr[sel]
        sub = sub[np.argsort(sub[:, 0], kind="stable")]
        starts = np.flatnonzero(np.r_[True, sub[1:, 0] != sub[:-1, 0]])
        for a, b in zip(starts, np.r_[starts[1:], len(sub)]):
            while self._in_prefill:          # a memory read, but still: leave the prefill its bandwidth
                time.sleep(0.002)
            cr.gather(l, int(sub[a, 0]), p, sub[a:b, 1], dst_c, dst_s, sub[a:b, 2])
        job.n_from_slab += int(len(sub))
        return [t for t, s_ in zip(lst, sel) if not s_]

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
        if not blocks or self.settings.debug_nopoison:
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

    def layout_plan(self, job, l, p):
        """Index plan of one (layer, proj) switch, shared by the sync and the async apply.  None if the key
        has nothing to do.  dst_old <- src_old: kept blocks (arena slot -> new slot); dst_new <- jn: staged
        blocks (staging index -> new slot); ro / ki: the new row_off / k_index."""
        a = self.arenas[l][p]
        tgt = job.target[(l, p)]
        adds, rems = job.adds.get((l, p), []), job.removes.get((l, p), [])
        if not adds and not rems:
            return None
        nbk = self.K[p] // BLK
        old = np.array([e * nbk + b for e, b in a.content], np.int64)
        tg = np.array([e * nbk + b for e, b in tgt], np.int64)
        ad = np.array([e * nbk + b for e, b, _ in adds], np.int64)
        aj = np.array([j for _, _, j in adds], np.int64)
        in_old = np.isin(tg, old)
        old_order = np.argsort(old)
        src_old = old_order[np.searchsorted(old[old_order], tg[in_old])] if in_old.any() else np.zeros(0, np.int64)
        dst_old = np.nonzero(in_old)[0]
        dst_new = np.nonzero(~in_old)[0]
        jn = np.zeros(0, np.int64)
        if dst_new.size:
            ad_order = np.argsort(ad)
            jn = aj[ad_order[np.searchsorted(ad[ad_order], tg[dst_new])]]
        n = len(tgt)
        cnt = np.bincount(tg // nbk, minlength=self.E) * BLK if n else np.zeros(self.E, np.int64)
        ro = np.zeros(self.E + 1, np.int32); ro[1:] = np.cumsum(cnt)
        ki = ((tg % nbk)[:, None] * BLK + np.arange(BLK)[None]).reshape(-1).astype(np.int32) if n else np.zeros(0, np.int32)
        return dict(n=n, tgt=list(tgt), adds=[(e, b) for e, b, _ in adds], rems=list(rems), src_old=src_old,
                    dst_old=dst_old, dst_new=dst_new, jn=jn, ro=ro, ki=ki)

    def _apply_key(self, job, l, p):
        pl = self.layout_plan(job, l, p)
        if pl is None:
            return 0, 0
        a = self.arenas[l][p]
        self._restore_batch(l, p, pl["rems"])
        sc_codes, sc_scales = self._scratch[p]
        cv = sc_codes.view(a.cap, CODE_ROWS, a.n); sv = sc_scales.view(a.cap, 1, a.n)
        ac = a.codes.view(a.cap, CODE_ROWS, a.n); asv = a.scales.view(a.cap, 1, a.n)
        dev = self.device
        if pl["dst_old"].size:
            so = torch.as_tensor(pl["src_old"], device=dev); do = torch.as_tensor(pl["dst_old"], device=dev)
            cv[do] = ac[so]; sv[do] = asv[so]
        if pl["dst_new"].size:
            jn = pl["jn"]
            j0, j1 = int(jn.min()), int(jn.max()) + 1    # one contiguous slice of the pinned staging
            cuda = dev.type == "cuda"
            c_dev = job.staged[p][0][j0:j1].to(dev, non_blocking=cuda)
            s_dev = job.staged[p][1][j0:j1].to(dev, non_blocking=cuda)
            sn = torch.as_tensor(jn - j0, device=dev); dn = torch.as_tensor(pl["dst_new"], device=dev)
            cv[dn] = c_dev[sn]; sv[dn] = s_dev[sn]
        n = pl["n"]
        if n:
            a.codes[: n * CODE_ROWS].copy_(sc_codes[: n * CODE_ROWS])
            a.scales[:n].copy_(sc_scales[:n])
        a.row_off.copy_(torch.as_tensor(pl["ro"]))
        if n:
            a.k_index[: n * BLK].copy_(torch.as_tensor(pl["ki"]).to(torch.uint16))
        self._poison_batch(l, p, pl["adds"])
        a.content = list(pl["tgt"])
        return len(pl["adds"]), len(pl["rems"])

    # ── async apply (SGLANG_PRISM_REPLAN_ASYNC_APPLY) ──────────────────────────
    @staticmethod
    def _pinned(arr, dtype=None):
        t = torch.as_tensor(np.ascontiguousarray(arr))
        if dtype is not None:
            t = t.to(dtype)
        return t.pin_memory()

    def _build_layer(self, job, l):
        """Side stream: the new content of every changed projection of layer l into the scratch buffers
        (kept blocks D2D from the live arena, staged blocks H2D into the landing buffer, then scattered).
        Decode keeps reading the live arena meanwhile (read-only).  Returns (plans, event)."""
        dev, side = self.device, self._side
        plans = {}
        if self._last_flip_ev is not None:
            side.wait_event(self._last_flip_ev)   # scratch reuse + the arena state the plan was computed on
        with torch.cuda.stream(side):
            for p in PROJS:
                if (l, p) not in job.target:
                    continue
                pl = self.layout_plan(job, l, p)
                if pl is None:
                    continue
                a = self.arenas[l][p]
                sc_codes, sc_scales = self._scratch[p]
                cv = sc_codes.view(a.cap, CODE_ROWS, a.n); sv = sc_scales.view(a.cap, 1, a.n)
                ac = a.codes.view(a.cap, CODE_ROWS, a.n); asv = a.scales.view(a.cap, 1, a.n)
                if pl["dst_old"].size:
                    so = self._pinned(pl["src_old"]).to(dev, non_blocking=True)
                    do = self._pinned(pl["dst_old"]).to(dev, non_blocking=True)
                    cv[do] = ac[so]; sv[do] = asv[so]
                if pl["dst_new"].size:
                    # this key's staged blocks are one contiguous staging range; land them in chunks of the
                    # landing buffer (same side stream, so a chunk is scattered before the next overwrites it)
                    order = np.argsort(pl["jn"], kind="stable")
                    jn, dst = pl["jn"][order], pl["dst_new"][order]
                    lc, ls = self._landing[p]
                    step = lc.shape[0]
                    for c0 in range(0, jn.size, step):
                        js, ds = jn[c0: c0 + step], dst[c0: c0 + step]
                        j0, n_ = int(js[0]), js.size
                        assert int(js[-1]) - j0 + 1 == n_, "staged range of a key is not contiguous"
                        lc[:n_].copy_(job.staged[p][0][j0: j0 + n_], non_blocking=True)
                        ls[:n_].copy_(job.staged[p][1][j0: j0 + n_], non_blocking=True)
                        dn = self._pinned(ds).to(dev, non_blocking=True)
                        cv[dn] = lc[:n_]; sv[dn] = ls[:n_]
                # the flip's small H2D sources, pinned now (kept alive by the plan until the job ends)
                pl["ro_t"] = self._pinned(pl["ro"])
                pl["ki_t"] = self._pinned(pl["ki"], torch.int32).to(torch.uint16) if pl["n"] else None
                if pl["ki_t"] is not None and not pl["ki_t"].is_pinned():
                    pl["ki_t"] = pl["ki_t"].pin_memory()
                plans[p] = pl
            ev = torch.cuda.Event()
            ev.record(side)
        return plans, ev

    def _needs_host(self, l, plans) -> bool:
        """Does the flip of layer l write host memory that kt reads during a step (cold score tables, the
        kt expert mask)?  Then the host first waits for the previous step to finish."""
        if self._ktmask.get(l) is not None:
            return True
        for p, pl in plans.items():
            for e, b in pl["adds"] + pl["rems"]:
                if int(self.base_tier[p][l, e, b]) == 2:
                    return True
        return False

    def _table_write_async(self, l, p, blocks, poison: bool):
        """Poison (NaN) / restore the static-tier score rows of these blocks.  Warm tables (device): enqueued
        on the current (decode) stream from pinned sources, originals from the host snapshot.  Cold tables
        (host, kt): written directly (the caller has waited for the previous step)."""
        if not blocks or (self.settings.debug_nopoison and poison):
            return []
        keep = []
        eb_all = np.array(blocks, np.int64)
        tiers = self.base_tier[p][l, eb_all[:, 0], eb_all[:, 1]]
        for tier in (1, 2):
            sel = eb_all[tiers == tier]
            if not len(sel):
                continue
            if not poison:
                ents = [self._poisoned.pop((l, p, int(e), int(b)), None) for e, b in sel]
                m = np.array([x is not None for x in ents], bool)
                sel = sel[m]; ents = [x for x in ents if x is not None]
                if not len(sel):
                    continue
            starts = self._block_rows(l, p, tier)[sel[:, 0], sel[:, 1]]
            if (starts < 0).any():
                bad = sel[starts < 0][0]
                raise RuntimeError(f"L{l} {p} e{bad[0]} block {bad[1]}: not a contiguous 32-row block in tier {tier}")
            t = self._table(l, p, tier)
            if t is None:
                raise RuntimeError(f"L{l} {p}: no live score table for tier {tier}")
            rows = (starts[:, None] + np.arange(BLK)[None]).reshape(-1)
            if poison:
                if t.is_cuda:
                    orig = self._warm_orig[(l, p)][rows].reshape(len(sel), BLK)
                else:
                    orig = t[torch.as_tensor(rows)].reshape(len(sel), BLK).numpy().copy()
                for (e, b), o in zip(sel.tolist(), orig):
                    self._poisoned[(l, p, e, b)] = (tier, o)
                vals = np.full(rows.size, np.nan, np.float32)
            else:
                vals = np.stack([o for _, o in ents]).reshape(-1).astype(np.float32)
            if t.is_cuda:
                r_t, v_t = self._pinned(rows), self._pinned(vals)
                t.index_copy_(0, r_t.to(t.device, non_blocking=True), v_t.to(t.device, t.dtype, non_blocking=True))
                keep += [r_t, v_t]
            else:
                t[torch.as_tensor(rows)] = torch.as_tensor(vals, dtype=t.dtype)
        return keep

    def _flip_layer(self, job, l, plans, ev_build):
        """Decode stream, between two steps: switch layer l to the content built on the side stream.  Any
        exception here leaves the layer half switched and is fatal (_apply_fatal)."""
        try:
            return self._flip_layer_inner(job, l, plans, ev_build)
        except Exception as err:
            self._apply_fatal(f"async apply (switch) of layer {l}", err)

    def _flip_layer_inner(self, job, l, plans, ev_build):
        # Consistency point: everything a decode step reads changes between two steps.  Device state (arena
        # codes / scales, k_index, row_off, warm score tables, warm skip vectors, prefill masks) is written on
        # the decode stream after main.wait_event(ev_build), so the next replay, enqueued on the same stream
        # after this hook, sees all of it and the previous step none of it.  Host state that kt reads during
        # a step (cold score tables, kt expert mask) is written only after the host waited for the previous
        # step (_needs_host), and before the next replay is enqueued.
        main = torch.cuda.current_stream(self.device)
        if self._needs_host(l, plans):
            ev = torch.cuda.Event()
            ev.record(main)
            ev.synchronize()                  # the previous step (and its kt work) is finished
        main.wait_event(ev_build)
        keep = []
        na = nr = 0
        for p, pl in plans.items():
            a = self.arenas[l][p]
            keep += self._table_write_async(l, p, pl["rems"], poison=False)
            n = pl["n"]
            sc_codes, sc_scales = self._scratch[p]
            if n:
                a.codes[: n * CODE_ROWS].copy_(sc_codes[: n * CODE_ROWS])
                a.scales[:n].copy_(sc_scales[:n])
                a.k_index[: n * BLK].copy_(pl["ki_t"], non_blocking=True)
            a.row_off.copy_(pl["ro_t"], non_blocking=True)
            keep += self._table_write_async(l, p, pl["adds"], poison=True)
            a.content = list(pl["tgt"])
            na += len(pl["adds"]); nr += len(pl["rems"])
        self._update_skips(l)
        self._update_prefill_set(l)
        ev = torch.cuda.Event()
        ev.record(main)
        self._last_flip_ev = ev
        job.keep.append((plans, keep))       # pinned sources stay alive until the job is done
        return na, nr

    def _async_fallback(self, why: str) -> None:
        """Switch to the default (sync) apply for the rest of the run; logged once.  Nothing half-applied:
        a build only writes the scratch / landing buffers, the arena changes at the flip.  Strict mode: a
        fallback is a failure (the measured configuration would not be the requested one)."""
        was = self.opts.async_apply
        if was:
            logger.warning("[prism] turn re-plan: async apply unavailable (%s); using the default apply", why)
        self.opts.async_apply = False
        self.async_fallback = why
        if was and self.strict:
            self._stop(f"turn re-plan async apply fell back to the default apply ({why}) in strict mode")

    def _init_apply(self, job):
        if not hasattr(job, "pending"):
            if self.opts.async_apply:
                job.pending = sorted({l for (l, p) in job.target
                                      if job.adds.get((l, p)) or job.removes.get((l, p))})
            else:
                job.pending = sorted({l for l, _ in job.target})
            job.apply_s = 0.0; job.nadd = job.nrem = 0; job.steps = 0; job.max_step_s = 0.0
            job.built = None; job.keep = []

    def apply_step_async(self, job) -> Optional[dict]:
        """One step boundary: flip the layer built on the previous step, then build the next one on the side
        stream (it overlaps the coming decode step).  Returns the stats row when the job is fully applied."""
        t0 = time.perf_counter()
        self._init_apply(job)
        if job.built is not None:
            l, plans, ev_b = job.built
            na, nr = self._flip_layer(job, l, plans, ev_b)
            job.nadd += na; job.nrem += nr
            job.built = None
        if job.pending:
            l = job.pending.pop(0)
            try:
                plans, ev_b = self._build_layer(job, l)
            except RuntimeError as err:          # e.g. OOM of an index tensor: finish this job with the sync apply
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                job.pending.insert(0, l)
                self._async_fallback(f"build L{l}: {err}")
                dt = time.perf_counter() - t0
                job.apply_s += dt; job.steps += 1; job.max_step_s = max(job.max_step_s, dt)
                return None
            job.built = (l, plans, ev_b)
        dt = time.perf_counter() - t0
        job.apply_s += dt; job.steps += 1; job.max_step_s = max(job.max_step_s, dt)
        if job.pending or job.built is not None:
            return None
        self._stage_free = self._last_flip_ev       # staging H2D reads completed before the last flip
        return self._finish_job(job, mode="async")

    def _update_skips(self, l):
        """Expert-level skip after layer l changed: warm phase skip when every warm block of that phase is
        in the delta tier; kt expert mask when every cold block of all three projections is."""
        if l not in self._wskip:
            return None
        # SGLANG_PRISM_REPLAN_WARM_SKIP=0: never take fully promoted experts off the warm/kt path (row-level
        # masking only; with KT_SKIP=0 and SCAN_NS_PER_KB=0 that is the original row-level re-plan).
        if not self.settings.warm_skip:
            self._update_prom_units(l, None, None, None)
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
        fgu, fdn = full(1, ("gate", "up")), full(1, ("down",))
        if self.opts.async_apply and sgu.is_cuda:
            # stream-ordered from pinned memory: a pageable copy would block the host on the decode stream
            sgu.copy_(torch.as_tensor(fgu).pin_memory(), non_blocking=True)
            sdn.copy_(torch.as_tensor(fdn).pin_memory(), non_blocking=True)
        else:
            sgu.copy_(torch.as_tensor(fgu))
            sdn.copy_(torch.as_tensor(fdn))
        fc = full(2, PROJS)
        if self._ktmask.get(l) is not None and self._kt_decode_skip:
            if self._ktmask_saved is not None:          # inside a prefill: update the saved decode copy
                self._ktmask_saved[l] = torch.as_tensor(fc.astype(np.uint8))
            else:
                self._ktmask[l].copy_(torch.as_tensor(fc.astype(np.uint8)))
        kt_on = self._ktmask.get(l) is not None and self._kt_decode_skip
        self._update_prom_units(l, fgu, fdn, fc if kt_on else None)
        out = int(fgu.sum()), int(fdn.sum()), int(fc.sum()) if kt_on else 0    # host counts: no device read
        self.__dict__.setdefault("_skip_host", {})[l] = out
        return out

    def _update_prom_units(self, l, fgu, fdn, fc) -> None:
        """Threshold controller: per expert, the mask units (pairs, 16 per block) of its promoted rows that a
        static tier still scans and counts in total -- not the rows of an expert that tier skips (fgu / fdn:
        warm phase skip, fc: kt expert mask; None = nothing skipped).  The step kernel takes them off total,
        so promoted rows count like hot rows.  Written at the same consistency point as the skip masks."""
        pu = self._prom_dev.get(l)
        if pu is None:
            return
        none = np.zeros(self.E, bool)
        units = np.zeros((3, self.E), np.int64)
        for pi, p in enumerate(PROJS):
            fw = (fgu if p != "down" else fdn)
            fw = none if fw is None else fw
            fk = none if fc is None else fc
            for e, b in self.arenas[l][p].content:
                tier = int(self.base_tier[p][l, e, b])
                if (tier == 1 and not fw[e]) or (tier == 2 and not fk[e]):
                    units[pi, e] += BLK // 2
        if self.opts.async_apply and pu.is_cuda:
            pu.copy_(torch.as_tensor(units).pin_memory(), non_blocking=True)
        else:
            pu.copy_(torch.as_tensor(units))

    # ── prefill from VRAM (SGLANG_PRISM_REPLAN_PREFILL_VRAM) ────────────────────
    def prefill_set(self, l) -> np.ndarray:
        """[E] experts with at least one host (warm/cold) row whose host rows of all three projections are
        all in the delta tier of layer l."""
        ok = np.ones(self.E, bool); any_rows = np.zeros(self.E, bool)
        for p in PROJS:
            prom = np.zeros((self.E, self.K[p] // BLK), bool)
            for e, b in self.arenas[l][p].content:
                prom[e, b] = True
            host = self.base_tier[p][l] != 0
            ok &= ~(host & ~prom).any(-1)
            any_rows |= host.any(-1)
        return ok & any_rows

    def _update_prefill_set(self, l) -> None:
        """After layer l changed: the host set and its device masks (stream-ordered, so a prefill enqueued
        after the switch sees the new set and the new arena together)."""
        if not self.opts.prefill_vram or l not in self._pv_host:
            return
        S = self.prefill_set(l)
        self._pv_host[l] = S
        keep, s = torch.as_tensor(~S), torch.as_tensor(S)
        if self._pv_s[l].is_cuda:
            keep, s = keep.pin_memory(), s.pin_memory()
            self._pv_keep[l].copy_(keep, non_blocking=True)
            self._pv_s[l].copy_(s, non_blocking=True)
        else:
            self._pv_keep[l].copy_(keep); self._pv_s[l].copy_(s)

    def prefill_plan(self, layer, topk_ids, flow) -> Optional[dict]:
        """Called by the executor for each eager grouped (prefill) layer call, before the cold submit.  None:
        this call runs exactly as before.  Otherwise {warm_g, cold_g, delta_g}: groupings for the warm tier and
        the cold GPU view (fully promoted experts get no tiles) and for the delta tier (only those experts);
        when kt computes cold on the CPU, only experts without cold rows qualify (see below).  Declined (None)
        when a path cannot skip an expert: cold hybrid split, warm on the kt CPU instance, no qualifying expert."""
        if not self.opts.prefill_vram or flow.masking or flow.grouping is None or flow.graph_flow:
            return None
        S = self._pv_host.get(layer)
        if S is None or not S.any():
            return None
        if flow.hybrid or flow.cpu_warm:
            return None
        from sglang.srt.layers.moe.prism.grouping import build_grouping

        if flow.cpu_cold:
            # kt computes the cold rows on the CPU in this call.  Its per-expert skip mask
            # (set_node_gpu_experts_mask) has no effect on the partial path in this kt build (measured on GPU
            # 2026-12-01: kt partials identical with the mask all 0 and all 1, M = 1..40), so an expert with
            # cold rows cannot leave kt: only experts without cold rows (their host rows are all warm) move.
            S = S & self._pv_nocold[layer]
            if not S.any():
                return None
            dev = self._pv_s[layer].device
            s_t = torch.as_tensor(S)
            keep_t = torch.as_tensor(~S)
            if dev.type == "cuda":
                s_t, keep_t = s_t.pin_memory().to(dev, non_blocking=True), keep_t.pin_memory().to(dev, non_blocking=True)
        else:
            s_t, keep_t = self._pv_s[layer], self._pv_keep[layer]
        g_keep = build_grouping(topk_ids, self.E, expert_mask=keep_t)
        g_s = build_grouping(topk_ids, self.E, expert_mask=s_t)
        self.n_prefill_vram = getattr(self, "n_prefill_vram", 0) + 1
        return {"warm_g": g_keep, "cold_g": g_keep if flow.cold_on_gpu else None, "delta_g": g_s}

    def run_gateup_prefill(self, layer, hidden, topk_ids, topk_w32, m, k, inter, grouping):
        buf = torch.zeros(m, k, 2 * inter, dtype=torch.bfloat16, device=hidden.device)
        self.tiers[layer]["gateup"].run(hidden, topk_ids, topk_w32, buf, inter, masking=False, grouping=grouping)
        return buf

    def run_down_prefill(self, layer, act2d, topk_ids, topk_w32, m, k, h, grouping):
        buf = torch.zeros(m, k, h, dtype=torch.bfloat16, device=act2d.device)
        self.tiers[layer]["down"].run(act2d, topk_ids, topk_w32, buf, 0, x_row_is_pair=True, masking=False,
                                      grouping=grouping)
        return buf

    def apply_job(self, job: Job, layers=None) -> Optional[dict]:
        """Main thread, between decode steps.  `layers`: apply only these layers now (the rest on later
        steps, bounding the per-step stall); returns the stats row once the whole job is applied."""
        t0 = time.perf_counter()
        cuda = self.device.type == "cuda"
        if not hasattr(job, "pending"):
            job.pending = sorted({l for l, _ in job.target})
            job.apply_s = 0.0; job.nadd = job.nrem = 0; job.steps = 0; job.max_step_s = 0.0
            job.built = None; job.keep = []
        todo = job.pending if layers is None else [l for l in job.pending if l in set(layers)]
        # Consistency point: the device is idle (synchronize on every stream: in-flight replays and their kt
        # work are done) and no step starts before this returns (it runs before the next replay is enqueued,
        # and synchronizes again at the end).  Restore, copies, row_off / k_index, poison and skip masks of a
        # layer all land in that window.  An exception in it can leave a layer whose data and masks disagree
        # (rows computed twice or not at all): fatal in every mode.
        l = None
        try:
            if cuda:
                torch.cuda.synchronize()
            for l in todo:
                for p in PROJS:
                    if (l, p) in job.target:
                        na, nr = self._apply_key(job, l, p)
                        job.nadd += na; job.nrem += nr
                self._update_skips(l)
                self._update_prefill_set(l)
            if cuda:
                torch.cuda.synchronize()
        except Exception as err:
            self._apply_fatal(f"apply of layer {l}" if l is not None else "apply (device sync)", err)
        job.pending = [l for l in job.pending if l not in set(todo)]
        dt = time.perf_counter() - t0
        job.apply_s += dt; job.steps += 1; job.max_step_s = max(job.max_step_s, dt)
        if job.pending:
            return None
        return self._finish_job(job, mode="sync")

    def _finish_job(self, job, mode: str) -> dict:
        """Stats row of a fully applied (or gated-out) job; log + placement dump."""
        resident = sum(len(self.arenas[l][p].content) * self.blk_bytes[p] for l in self.arenas for p in PROJS)
        row = {"seq": job.seq, "tokens": job.tokens, "adds": job.nadd, "removes": job.nrem,
               "h2d_bytes": int(sum(len(v) * self.blk_bytes[q] for (l, q), v in job.adds.items())),
               "resident_bytes": int(resident), "pred_lat_us": round(job.pred_lat_us, 1),
               "solve_s": round(job.solve_s, 4), "stage_s": round(job.stage_s, 3),
               "apply_s": round(job.apply_s, 4), "apply_steps": job.steps, "max_step_stall_s": round(job.max_step_s, 4),
               "wait_s": round(time.perf_counter() - job.t_start, 2), "pending_bytes": job.pending_bytes,
               "from_warm_store": job.n_from_warm, "cold_source": job.cold_source, "cold_bytes": job.cold_bytes,
               "from_cold_slab": job.n_from_slab, "skips": self._skip_counts(),
               "error": job.error, "t": time.time()}
        if getattr(job, "kind", None) == "reset":
            return row                               # reset() counts and logs its own row
        if self.n_resets:
            row["reset_epoch"] = self.n_resets       # jobs after the n-th reset (seq restarts at each reset)
        if self.opts != ReplanOpts():                # new fields only when an overhead control is on
            row.update(mode=mode, stage_mode=getattr(job, "stage_mode", None), gate=job.gate,
                       deferred=self.n_deferred, min_tokens=self._min_tokens_now)
        if mode == "skipped":
            self.jobs_gated += 1
        else:
            self.jobs_applied += 1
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
        """Prior-only fill (job 1).  A failed solve / staging leaves the delta tier empty (later jobs can still
        fill it): load_fill = "failed", re-plan stays on.  Any other exception turns re-plan off."""
        try:
            job = self.start_job(sync=True, prior_only=True)
            self._job = None
            if job.error is None:
                self.apply_job(job)
                self.load_fill = "ok"
            else:
                self.load_fill = "failed"
                self._job_failed(job, "load-time fill")
            self.mark_load_state()             # what reset() returns to (empty after a failed fill)
        except ReplanFatal:
            self.load_fill = "failed"
        except Exception as err:
            self.load_fill = "failed"
            self._fail("load-time fill", err)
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
                    self._job_failed(job, f"job {job.seq}")
                    return
                if job.skipped:                   # gated out: nothing moves, no device sync
                    self._init_apply(job)
                    row = self._finish_job(job, mode="skipped")
                elif self.opts.async_apply:
                    row = self.apply_step_async(job)
                else:
                    self._init_apply(job)
                    chunk = job.pending[: self.layers_per_step] if self.layers_per_step > 0 else None
                    row = self.apply_job(job, layers=chunk)
                if row is not None:
                    self._job = None
                    self._after_job(job)
                    if getattr(self, "_turn_pending", False) and not (self.max_jobs and self._seq >= self.max_jobs):
                        self._turn_pending = False
                        self.start_job()          # a turn boundary passed while that job was in flight
        except ReplanFatal:
            return                                # an apply failed: already logged and stopping
        except Exception as err:
            self._fail("decode step hook", err)

    # ── reset to the just-loaded state (module docstring, "Reset") ──────────────
    def mark_load_state(self) -> None:
        """Remember the current delta content and job counter as the state reset() returns to (called by
        _initial_fill after the load-time fill; tests that fill with their own job call it themselves)."""
        self._load_content = {(l, p): list(self.arenas[l][p].content) for l in self.arenas for p in PROJS}
        self._seq_at_load = self._seq

    def quiesce(self) -> dict:
        """Take any job in flight out of the way without leaving a half-applied placement.  Main thread,
        between requests (no decode step running).  A staging thread is waited for (it cannot be interrupted;
        it writes only that job's staging buffers), then the job is dropped:
        * not applied yet (staging / staged / gated out): nothing moved;
        * default apply, some layers switched: every layer switch is complete in itself (data, row_off /
          k_index, poison, skip masks of a layer change together in apply_job), so the placement is
          consistent -- partly old, partly new -- and reset() restores from it like from any placement;
        * async apply, a layer built but not switched: the build wrote only the scratch / landing buffers;
          the device sync below waits for it, the arena never saw it."""
        out = {}
        self._in_prefill = False                 # a staging thread pauses while this is set
        if self._ktmask_saved is not None:       # a prefill forward that never reached its end
            for l, m in self._ktmask_saved.items():
                self._ktmask[l].copy_(m)
            self._ktmask_saved = None
        job, th = self._job, self._thread
        if job is not None:
            t0 = time.perf_counter()
            state = "staging" if not job.done.is_set() else "staged"
            if th is not None and th.is_alive():
                th.join()
            job.done.wait()
            if hasattr(job, "pending"):
                state = "built" if getattr(job, "built", None) is not None else "partially_applied"
            out = {"seq": job.seq, "state": state, "wait_s": round(time.perf_counter() - t0, 4),
                   "layers_left": len(getattr(job, "pending", []) or [])}
            logger.info("[prism] turn re-plan reset: dropped job %d (%s)", job.seq, state)
        if self.device.type == "cuda":
            torch.cuda.synchronize()             # side-stream builds, staging H2D reads, earlier steps
        self._job = None
        self._thread = None
        self._turn_pending = False
        return out

    def _restore_job(self, target: dict) -> Job:
        """A job toward `target` ((l, p) -> [(e, blk)]): no solve, no gate, no byte cap; adds staged now, on
        the caller (the default staging path, as for the load-time fill).  Cold-tier adds come from the same
        source as a job's (SGLANG_PRISM_REPLAN_COLD_SOURCE: _stage_torch reads kt's slab when it was selected)."""
        self._select_cold_source()               # no-op once chosen (at the last layer's registration)
        job = Job(seq=self._seq_at_load, t_start=time.perf_counter(), cold_source=self.cold_source)
        job.kind = "reset"
        nstage = {p: 0 for p in PROJS}
        t0 = time.perf_counter()
        for key in sorted((l, p) for l in self.arenas for p in PROJS):
            l, p = key
            cur, tgt = set(self.arenas[l][p].content), sorted(target.get(key, []))
            adds = sorted(set(tgt) - cur)
            job.target[key] = tgt
            job.removes[key] = sorted(cur - set(tgt))
            job.adds[key] = [(e, b, nstage[p] + i) for i, (e, b) in enumerate(adds)]
            nstage[p] += len(adds)
        job.solve_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        try:
            job.staged = self._staging_views(nstage, False)
            if any(nstage.values()):
                self._stage_torch(job)
        except Exception as err:                 # nothing applied; reset() reports it
            job.error = repr(err)
            logger.exception("[prism] turn re-plan reset: staging failed")
        job.stage_s = time.perf_counter() - t1
        job.stage_mode = "torch"
        job.cold_bytes = self._cold_bytes(job)
        job.done.set()
        return job

    def _zero_tails(self) -> None:
        """Arena slots past the content (never read: row_off bounds every kernel) back to the zeros a fresh
        arena has, so the arena bytes equal the just-loaded ones exactly."""
        for ar in self.arenas.values():
            for a in ar.values():
                n = len(a.content)
                a.codes[n * CODE_ROWS:].zero_()
                a.scales[n:].zero_()
                a.k_index[n * BLK:].zero_()

    def reset(self) -> dict:
        """Back to the just-loaded state, without a restart (benchmarks of independent requests).  Main
        thread, between requests: the caller guarantees no request is running (the server endpoint refuses
        otherwise).  The delta content returns to the load-time fill through a normal apply (only the diff
        moves; apply failures are fatal as always), the routing counters and every piece of job bookkeeping
        return to their post-load values.  Raises RuntimeError when it cannot (re-plan disabled after a failure,
        a failed staging of the restore): the placement is then consistent but not the load-time one."""
        t0 = time.perf_counter()
        dropped = self.quiesce()
        info = {"kind": "reset", "epoch": self.n_resets + 1, "dropped_job": dropped or None}
        if not self.enabled and self.load_fill != "pending":
            raise RuntimeError(f"turn re-plan is disabled ({self.disabled_reason}); its placement is left as last "
                               f"applied and cannot be reset")
        if self.recorder is not None:
            d, pf = self._counts()
            info["decode_tokens_cleared"] = int(d[0].sum() // self.top_k)
            info["prefill_tokens_cleared"] = int(pf[0].sum() // self.top_k)
            self.recorder.reset()
        moved = {"adds": 0, "removes": 0, "h2d_bytes": 0, "stage_s": 0.0, "apply_s": 0.0,
                 "cold_source": self.cold_source, "cold_bytes": 0, "from_cold_slab": 0}
        if self._load_content is not None:
            job = self._restore_job(self._load_content)
            if job.error is not None:
                self._job_failed(job, "reset")
                raise RuntimeError(f"turn re-plan reset failed while staging: {job.error}")
            if any(job.adds.values()) or any(job.removes.values()):
                row = self.apply_job(job)        # fatal on failure (ReplanFatal), like every apply
                moved = {k: row[k] for k in ("adds", "removes", "h2d_bytes", "stage_s", "apply_s", "cold_source",
                                             "cold_bytes", "from_cold_slab")}
        elif any(a.content for ar in self.arenas.values() for a in ar.values()):
            raise RuntimeError("turn re-plan reset: no load-time state recorded but the delta tier holds blocks")
        self._zero_tails()
        # job bookkeeping, as right after the load-time fill
        self._seq = self._seq_at_load
        self._last_prefill = None
        self._min_tokens_now = self.opts.min_decode_tokens
        self.__dict__.pop("_backoff_k", None)
        self.__dict__.pop("_last_vals", None)
        self._last_job_dtok = 0.0
        self._tok_ema = float(self.opts.horizon_init)
        self._last_job_start_tok = None
        self.n_deferred = 0
        self._stage_free = None
        self._last_flip_ev = None
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.n_resets += 1
        info.update(moved)
        info.update(resident_bytes=int(sum(len(self.arenas[l][p].content) * self.blk_bytes[p]
                                           for l in self.arenas for p in PROJS)),
                    seconds=round(time.perf_counter() - t0, 4), t=time.time())
        self.last_reset = info
        self.stats.append(info)
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(info) + "\n")
        logger.info("[prism] turn re-plan reset: %s", info)
        if self.dump_path:
            self.placement_dump(self.dump_path)
        return info

    # ── failure handling (module docstring, "Configuration and failures") ────────
    def _stop(self, message: str, exc: Optional[BaseException] = None) -> None:
        """Fail-stop: one CRITICAL line, then on_fatal (terminate_server: stops the server process tree)."""
        self.enabled = False
        if self.disabled_reason is None:
            self.disabled_reason = message
        logger.critical("[prism] %s", message, exc_info=exc)
        self.on_fatal(message)

    def _apply_fatal(self, what: str, err: BaseException) -> None:
        """A failure inside an apply: the placement may be inconsistent.  Fatal regardless of strict mode."""
        self.last_error = f"{what}: {err!r}"
        self.disabled_reason = f"fatal: {self.last_error}"
        self._stop(f"turn re-plan FATAL: {what} failed ({err!r}); the layer's delta-tier data and static-tier "
                   f"masks may disagree (rows computed twice or not at all), so the server stops. Restart it; "
                   f"unset SGLANG_PRISM_REPLAN_GB to serve without re-plan.", exc=err)
        raise ReplanFatal(self.last_error) from err

    def _fail(self, what: str, err: BaseException) -> None:
        """A re-plan failure outside an apply: re-plan off (one WARNING), the placement as last applied stays.
        Strict mode: fail-stop."""
        self.last_error = f"{what}: {err!r}"
        if self.enabled:
            self.enabled = False
            self.disabled_reason = self.last_error
            logger.warning("[prism] turn re-plan disabled: %s failed (%r); the placement as last applied stays",
                           what, err, exc_info=err)
        if self.strict:
            self._stop(f"turn re-plan failure in strict mode: {self.last_error}")

    def _job_failed(self, job, what: str) -> None:
        """A job whose solve / staging failed (job.error): nothing was applied; dropped.  Strict: fail-stop."""
        self.jobs_failed += 1
        self.last_error = f"{what}: {job.error}"
        logger.warning("[prism] turn re-plan %s failed (%s); dropped, placement unchanged", what, job.error)
        if self.strict:
            self._stop(f"turn re-plan failure in strict mode: {self.last_error}")

    def disable_at_startup(self, reason: str) -> None:
        """Re-plan cannot run in this server configuration: off before any fill, one WARNING, `reason` in
        status()["disabled_reason"].  Strict mode: fail-stop."""
        self.enabled = False
        self.disabled_reason = reason
        if self.strict:
            self._stop(f"turn re-plan cannot run (strict mode): {reason}")
            return
        logger.warning("[prism] turn re-plan disabled: %s", reason)

    def status(self) -> dict:
        """Observable state for the runtime / benchmarks (PrismRuntime.replan_status())."""
        return {"enabled": bool(self.enabled), "disabled_reason": self.disabled_reason, "strict": self.strict,
                "hook_installed": self.hook_installed, "load_fill": self.load_fill,
                "jobs_applied": self.jobs_applied, "jobs_gated": self.jobs_gated,
                "jobs_deferred": self.n_deferred, "jobs_failed": self.jobs_failed, "last_error": self.last_error,
                "async_apply": bool(self.opts.async_apply), "async_fallback": self.async_fallback,
                "kt_skip": bool(self._kt_decode_skip), "resets": self.n_resets, "cold_source": self.cold_source,
                "cold_source_reason": self.cold_source_reason}

    def _after_job(self, job) -> None:
        """SGLANG_PRISM_REPLAN_BACKOFF: after a gated-out job the next solve waits for EMA(decode tokens
        between jobs) x 2^k new decode tokens (k = consecutive gated-out jobs); an applied job resets it."""
        if not self.opts.backoff or job.gate is None:
            return
        if job.skipped:
            self._backoff_k = getattr(self, "_backoff_k", 0) + 1
            self._min_tokens_now = max(self.opts.min_decode_tokens, int(self._tok_ema * 2 ** self._backoff_k))
        else:
            self._backoff_k = 0
            self._min_tokens_now = self.opts.min_decode_tokens

    def _skip_counts(self):
        """Experts taken off the warm GEMV per phase; "kt" (experts kt's decode mask skips) only with
        SGLANG_PRISM_REPLAN_KT_SKIP=1."""
        if self.opts.async_apply:                  # host copies (a device read would wait for the decode stream)
            h = getattr(self, "_skip_host", {})
            out = {"warm_gu": sum(v[0] for v in h.values()), "warm_dn": sum(v[1] for v in h.values())}
            if self._kt_decode_skip:
                out["kt"] = sum(v[2] for v in h.values()) if any(m is not None for m in self._ktmask.values()) else 0
            return out
        gu = sum(int(v[0].sum()) for v in self._wskip.values()); dn = sum(int(v[1].sum()) for v in self._wskip.values())
        out = {"warm_gu": gu, "warm_dn": dn}
        if self._kt_decode_skip:
            out["kt"] = sum(int(m.sum()) for m in self._ktmask.values() if m is not None)
        return out

    def placement_dump(self, path: str) -> None:
        """Current delta content as JSON {layer: {proj: [[e, blk], ...]}} (for the static parity plan)."""
        out = {str(l): {p: [list(eb) for eb in self.arenas[l][p].content] for p in PROJS} for l in self.arenas}
        with open(path, "w") as fh:
            json.dump(out, fh)


def install_decode_hook(rp: TurnReplanner, register=None) -> None:
    """Run rp.on_decode_step() before every decode CUDA-graph replay, through the graph runner's pre-replay
    callback list (decode_cuda_graph_runner.register_pre_replay_callback; `register` overrides it in tests).
    Re-plan applies only there, so if the callback cannot be registered start-up fails here instead of
    serving with re-plan "on" and never applied."""
    try:
        if register is None:
            from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
                register_pre_replay_callback as register,
            )
        register(rp.on_decode_step)
    except Exception as err:
        raise RuntimeError(
            "[prism] turn re-plan is on (SGLANG_PRISM_REPLAN_GB > 0) but its decode pre-replay hook could not "
            f"be installed ({err!r}); refusing to start with re-plan never applied") from err
    rp.hook_installed = True
