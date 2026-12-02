"""Per-turn re-planned VRAM expert pool (decode only). Env-gated, default off.

What it is
----------
A fixed set of S VRAM slots, each holding one **whole** routed expert (all K rows of gate, up
and down) in the GPU store format (MXFP4 codes + E8M0 scales, K-major, identity row index).
Which (layer, expert) sits in which slot is a *plan* decision re-made at turn boundaries from
the routing this session has shown so far (causal), seeded at load time from the planner's
calibration routing prior. It is not an LRU: the pick is the planner's benefit-per-byte rule at
expert granularity (all slots cost the same VRAM, so the order is f[l,e] * live_bytes[l,e]),
made once per turn, with the migration bounded per job.

Decode correctness (nothing is computed twice)
----------------------------------------------
For a pooled expert the static tiers must contribute nothing:
  * GPU hot/warm tiers get `static_ids` where pooled experts are replaced by a dummy expert E
    whose row range is empty (row_off / thr tables are extended by one entry at registration);
    the kernels then write zeros for that pair.
  * the CPU cold tier skips it through kt's per-node expert mask (`gpu_experts_mask`, one pinned
    [E] u8 array per layer); kt writes zeros for skipped experts' partial rows.
  * the pool tier gets `pool_ids` (slot id, or the empty dummy slot S for non-pooled experts).
Prefill (eager, M > 1) ignores the pool: the static tiers hold every row of every expert, so the
executor zeroes the layer's kt mask around the cold submit/sync and passes the original ids.

Migration (between decode steps only)
-------------------------------------
`on_decode_step()` runs before every decode CUDA-graph replay (DecodeCudaGraphRunner.execute is
wrapped when the pool is on). At the first decode step of a turn it snapshots the recorder's
counters and starts a CPU job thread: solve (ms) -> diff vs residents -> read the added experts
from the checkpoint safetensors into a pinned staging area. A later decode step applies a ready
job: stream sync, H2D copies into the evicted slots, slot table / kt mask updates. Demotion is a
table + mask change only (the static tiers still hold every row).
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
_CKPT_W = {"gate": "w1", "up": "w3", "down": "w2"}
BLOCK_K = 32


# ── geometry ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class PoolGeometry:
    hidden: int
    inter: int

    def k(self, proj: str) -> int:
        return self.inter if proj == "down" else self.hidden

    def n(self, proj: str) -> int:
        return self.hidden if proj == "down" else self.inter

    def code_rows(self, proj: str) -> int:   # rows of the codes store per slot
        return self.k(proj) // 2

    def scale_rows(self, proj: str) -> int:
        return self.k(proj) // BLOCK_K

    def slot_bytes(self) -> int:
        return sum((self.code_rows(p) + self.scale_rows(p)) * self.n(p) for p in PROJS)


def e8m0_bytes(scales: torch.Tensor) -> torch.Tensor:
    """fp32 powers of two / float8_e8m0fnu / u8 -> E8M0 exponent bytes (same as the loader)."""
    if scales.dtype == torch.uint8:
        return scales
    if scales.dtype == getattr(torch, "float8_e8m0fnu", None):
        return scales.view(torch.uint8)
    bits = scales.float().contiguous().view(torch.int32)
    if torch.any(bits & 0x807FFFFF):
        raise ValueError("mxfp4 scales are not powers of two")
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def expert_rows(w: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One projection of one expert, checkpoint orientation (codes [N, K/2], scales [N, K/32])
    -> store orientation (codes [K/2, N], scales [K/32, N]) with the identity row index. This is
    exactly what the loader's gather produces for a full-K band (store_formats/loading.py)."""
    return (w.view(torch.uint8).t().contiguous(), e8m0_bytes(s).t().contiguous())


def expert_from_full(full, inter: int, e: int) -> dict:
    """{proj: (codes, scales)} from the loader's FullWeights (w13 [E,2I,H/2] gate-first)."""
    return {
        "gate": expert_rows(full.w13[e, :inter], full.w13_scale[e, :inter]),
        "up": expert_rows(full.w13[e, inter:], full.w13_scale[e, inter:]),
        "down": expert_rows(full.w2[e], full.w2_scale[e]),
    }


class CheckpointReader:
    """Reads one routed expert from the HF safetensors checkpoint (DeepSeek-V4 naming)."""

    def __init__(self, ckpt_dir: str, name_fmt: str = "layers.{l}.ffn.experts.{e}.{w}.{kind}"):
        self.dir = ckpt_dir
        self.name_fmt = name_fmt
        with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._files: dict = {}

    def _get(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        fn = self.weight_map[name]
        h = self._files.get(fn)
        if h is None:
            h = safe_open(os.path.join(self.dir, fn), "pt")
            self._files[fn] = h
        return h.get_tensor(name)

    def expert(self, layer: int, e: int) -> dict:
        out = {}
        for p in PROJS:
            w = self._get(self.name_fmt.format(l=layer, e=e, w=_CKPT_W[p], kind="weight"))
            s = self._get(self.name_fmt.format(l=layer, e=e, w=_CKPT_W[p], kind="scale"))
            out[p] = expert_rows(w, s)
        return out


# ── solver ──────────────────────────────────────────────────────────────────
def pick_experts(value: np.ndarray, slots: int) -> np.ndarray:
    """Flat indices (l*E+e) of the `slots` highest-value experts (ties: lower index first)."""
    flat = value.ravel()
    if slots >= flat.size:
        return np.arange(flat.size)
    order = np.argsort(-flat, kind="stable")
    return np.sort(order[:slots])


def estimate_freq(prior: np.ndarray, n0: float, decode_counts: np.ndarray, decode_tokens: float,
                  prefill_counts: np.ndarray, prefill_tokens: float) -> np.ndarray:
    """P(expert runs per decode token): calibration prior worth n0 tokens + all past decode + this
    turn's prefill (causal: nothing from the decode it is about to serve)."""
    return (n0 * prior + decode_counts + prefill_counts) / (n0 + decode_tokens + prefill_tokens)


@dataclass
class MigrationJob:
    seq: int
    adds: list = field(default_factory=list)       # [(slot, layer, expert, staging_idx)]
    evicts: list = field(default_factory=list)     # [(slot, layer, expert)]
    t_start: float = 0.0
    solve_s: float = 0.0
    stage_s: float = 0.0
    pending_after: int = 0                         # adds left for later jobs
    tokens: int = 0
    error: Optional[str] = None
    done: threading.Event = field(default_factory=threading.Event)


class ExpertPool:
    """See module docstring. `device` may be "cpu" for unit tests (no kernels then)."""

    def __init__(self, num_layers: int, num_experts: int, top_k: int, hidden: int, inter: int,
                 slots: int, device, *, prior: np.ndarray, live_bytes: np.ndarray,
                 n0: float = 512.0, staging_slots: int = 128, reader=None, replan: bool = True,
                 log_path: Optional[str] = None, fmt=None):
        self.L, self.E, self.top_k = int(num_layers), int(num_experts), int(top_k)
        self.geo = PoolGeometry(hidden, inter)
        self.S = int(slots)
        self.device = torch.device(device)
        self.prior = np.asarray(prior, dtype=np.float64)
        self.live = np.asarray(live_bytes, dtype=np.float64)
        assert self.prior.shape == (self.L, self.E) == self.live.shape
        self.n0 = float(n0)
        self.reader = reader
        self.replan = bool(replan)
        self.log_path = log_path
        self.fmt = fmt
        dev = self.device
        # stores: one (codes, scales) pair per projection, slot s owns rows [s*R, (s+1)*R)
        self.codes, self.scales, self.row_off, self.kidx = {}, {}, {}, {}
        for p in PROJS:
            n, cr, sr, k = self.geo.n(p), self.geo.code_rows(p), self.geo.scale_rows(p), self.geo.k(p)
            self.codes[p] = torch.zeros(self.S * cr, n, dtype=torch.uint8, device=dev)
            self.scales[p] = torch.zeros(self.S * sr, n, dtype=torch.uint8, device=dev)
            ro = torch.arange(self.S + 2, dtype=torch.int32) * k
            ro[-1] = ro[-2]                                   # slot S = empty dummy
            self.row_off[p] = ro.to(dev)
            self.kidx[p] = torch.arange(k, dtype=torch.int32).repeat(self.S).to(torch.uint16).to(dev)
        # slot tables: device [L, E] slot id (S = none); host mirrors
        self.slot_of_host = torch.full((self.L, self.E), self.S, dtype=torch.int64)
        self.slot_of = self.slot_of_host.to(dev)
        self.owner = [None] * self.S                          # slot -> (l, e)
        self.free = list(range(self.S))
        # kt masks: per layer, per numa node, pinned u8 [E] (1 = pooled -> kt skips)
        pin = dev.type == "cuda"
        self.masks = [torch.zeros(self.E, dtype=torch.uint8, pin_memory=pin) for _ in range(self.L)]
        self._mask_off = [False] * self.L
        self.tiers: dict = {}
        # staging (pinned) for migration jobs
        self.staging_slots = int(staging_slots)
        self._staging = None
        self._staging_free_evt = None
        # re-plan state
        self.recorder = None
        self._turn_flag = False
        self._job: Optional[MigrationJob] = None
        self._thread: Optional[threading.Thread] = None
        self._seq = 0
        self._last_prefill = np.zeros((self.L, self.E))
        self.stats: list = []
        self._initial = None

    # ── sizes / tiers ───────────────────────────────────────────────────
    @classmethod
    def slots_for_bytes(cls, hidden: int, inter: int, nbytes: float) -> int:
        return int(nbytes // PoolGeometry(hidden, inter).slot_bytes())

    def build_tiers(self):
        """GPU tier objects reading the pool stores (dense, device resident)."""
        from sglang.srt.layers.moe.prism.tiers import ResidentGateUp, ResidentTier
        from sglang.srt.layers.moe.prism.weights import TierShard

        def shard(p):
            k = self.geo.k(p)
            return TierShard(w_flat=self.codes[p], row_off=self.row_off[p], k_index=self.kidx[p],
                             contiguous=False, fmt=self.fmt, s_flat=self.scales[p], k_max=k)
        self.tiers = {"gateup": ResidentGateUp(shard("gate"), shard("up")),
                      "down": ResidentTier(shard("down"))}
        return self.tiers

    # ── initial plan (calibration prior) ──────────────────────────────────
    def initial_selection(self) -> np.ndarray:
        if self._initial is None:
            self._initial = pick_experts(self.prior * self.live, self.S)
        return self._initial

    def initial_layer_experts(self, layer: int) -> list:
        sel = self.initial_selection()
        return [int(i % self.E) for i in sel if i // self.E == layer]

    def write_slot(self, slot: int, rows: dict, non_blocking: bool = False) -> None:
        for p in PROJS:
            c, s = rows[p]
            cr, sr = self.geo.code_rows(p), self.geo.scale_rows(p)
            self.codes[p][slot * cr:(slot + 1) * cr].copy_(c, non_blocking=non_blocking)
            self.scales[p][slot * sr:(slot + 1) * sr].copy_(s, non_blocking=non_blocking)

    def _assign(self, slot: int, layer: int, e: int) -> None:
        old = self.owner[slot]
        if old is not None:
            ol, oe = old
            self.slot_of_host[ol, oe] = self.S
            self.masks[ol][oe] = 0
        self.owner[slot] = (layer, e)
        self.slot_of_host[layer, e] = slot
        self.masks[layer][e] = 1

    def fill_layer(self, layer: int, rows_of_expert) -> int:
        """Load-time fill of this layer's initial experts. rows_of_expert(e) -> {proj: (c, s)}."""
        n = 0
        for e in self.initial_layer_experts(layer):
            slot = self.free.pop(0)
            self.write_slot(slot, rows_of_expert(e))
            self._assign(slot, layer, e)
            n += 1
        self.slot_of.copy_(self.slot_of_host)
        return n

    # ── step path (graph-safe) ────────────────────────────────────────────
    def remap(self, layer: int, topk_ids: torch.Tensor):
        """-> (static_ids, pool_ids). static: pooled experts -> dummy E; pool: slot or dummy S."""
        pool_ids = self.slot_of[layer][topk_ids.long()]
        static_ids = torch.where(pool_ids < self.S, torch.full_like(pool_ids, self.E),
                                 topk_ids.long())
        return static_ids, pool_ids

    def masks_off(self, layer: int) -> None:
        """Prefill: kt computes every expert (the pool is not used)."""
        self._saved = getattr(self, "_saved", {})
        self._saved[layer] = self.masks[layer].clone()
        self.masks[layer].zero_()
        self._mask_off[layer] = True
        self._turn_flag = True

    def masks_on(self, layer: int) -> None:
        if self._mask_off[layer]:
            self.masks[layer].copy_(self._saved.pop(layer))
            self._mask_off[layer] = False

    # ── re-plan ───────────────────────────────────────────────────────────
    def _ensure_staging(self):
        if self._staging is None:
            pin = self.device.type == "cuda"
            self._staging = {p: (torch.empty(self.staging_slots, self.geo.code_rows(p), self.geo.n(p),
                                             dtype=torch.uint8, pin_memory=pin),
                                 torch.empty(self.staging_slots, self.geo.scale_rows(p), self.geo.n(p),
                                             dtype=torch.uint8, pin_memory=pin)) for p in PROJS}

    def plan_diff(self, freq: np.ndarray):
        """desired set -> (adds sorted by value desc, evict candidates sorted by value asc)."""
        value = freq * self.live
        want = set(pick_experts(value, self.S).tolist())
        have = {l * self.E + e for (l, e) in (o for o in self.owner if o is not None)}
        adds = sorted(want - have, key=lambda i: -value.flat[i])
        evicts = sorted(have - want, key=lambda i: value.flat[i])
        return adds, evicts

    def start_job(self, decode_counts: np.ndarray, prefill_counts: np.ndarray, sync: bool = False):
        """Solve + stage on a CPU thread. counts are cumulative [L, E] (decode, prefill)."""
        self._ensure_staging()
        self._seq += 1
        job = MigrationJob(seq=self._seq, t_start=time.perf_counter())
        k = self.top_k
        d_tok = decode_counts[0].sum() / k
        p_turn = np.maximum(prefill_counts - self._last_prefill, 0)
        self._last_prefill = prefill_counts.copy()
        p_tok = p_turn[0].sum() / k
        job.tokens = int(d_tok)
        free_evt = self._staging_free_evt

        def work():
            try:
                t0 = time.perf_counter()
                f = estimate_freq(self.prior, self.n0, decode_counts, d_tok, p_turn, p_tok)
                adds, evicts = self.plan_diff(f)
                n = min(len(adds), self.staging_slots, len(evicts) + len(self.free))
                job.pending_after = len(adds) - n
                job.solve_s = time.perf_counter() - t0
                if free_evt is not None:
                    free_evt.synchronize()          # previous job's H2D finished reading staging
                t1 = time.perf_counter()
                free = list(self.free)
                for j, i in enumerate(adds[:n]):
                    l, e = divmod(int(i), self.E)
                    rows = self.reader.expert(l, e)
                    for p in PROJS:
                        self._staging[p][0][j].copy_(rows[p][0])
                        self._staging[p][1][j].copy_(rows[p][1])
                    if free:
                        slot = free.pop(0)
                    else:
                        ev = int(evicts.pop(0))
                        el, ee = divmod(ev, self.E)
                        slot = int(self.slot_of_host[el, ee])
                        job.evicts.append((slot, el, ee))
                    job.adds.append((slot, l, e, j))
                job.stage_s = time.perf_counter() - t1
            except Exception as err:  # never take the server down
                job.error = repr(err)
                logger.exception("[prism] expert pool job %d failed", job.seq)
            finally:
                job.done.set()

        self._job = job
        if sync:
            work()
        else:
            self._thread = threading.Thread(target=work, name=f"prism-pool-job{job.seq}", daemon=True)
            self._thread.start()
        return job

    def apply_job(self, job: MigrationJob) -> dict:
        """Main thread, between decode steps. Returns the stats row."""
        t0 = time.perf_counter()
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.current_stream().synchronize()     # in-flight replays (and their kt tasks) done
        nbytes = 0
        for slot, l, e, j in job.adds:
            rows = {p: (self._staging[p][0][j], self._staging[p][1][j]) for p in PROJS}
            self.write_slot(slot, rows, non_blocking=cuda)
            if slot in self.free:
                self.free.remove(slot)
            self._assign(slot, l, e)
            nbytes += self.geo.slot_bytes()
        self.slot_of.copy_(self.slot_of_host, non_blocking=False)
        if cuda:
            evt = torch.cuda.Event()
            evt.record()
            self._staging_free_evt = evt
        row = {"seq": job.seq, "tokens": job.tokens, "adds": len(job.adds), "bytes": nbytes,
               "pending": job.pending_after, "solve_s": round(job.solve_s, 4),
               "stage_s": round(job.stage_s, 3), "apply_s": round(time.perf_counter() - t0, 4),
               "error": job.error, "t": time.time()}
        self.stats.append(row)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    def on_decode_step(self) -> None:
        """Hook before each decode replay: apply a ready job, or start one at a turn start."""
        if not self.replan or self.recorder is None:
            return
        try:
            job = self._job
            if job is not None:
                if not job.done.is_set():
                    return
                self._job = None
                if job.error is None and job.adds:
                    self.apply_job(job)
                if job.pending_after > 0:
                    self._turn_flag = True              # keep migrating next step
                return
            if self._turn_flag:
                self._turn_flag = False
                snap_d = self.recorder.route.to("cpu").numpy().astype(np.float64)
                snap_p = self.recorder.route_prefill.to("cpu").numpy().astype(np.float64)
                self.start_job(snap_d, snap_p)
        except Exception:
            logger.exception("[prism] expert pool step hook failed; re-plan disabled")
            self.replan = False


# ── assembly helpers ────────────────────────────────────────────────────────
def extend_for_dummy(tiers):
    """Rebuild a LayerTiers so hot/warm runners accept the dummy expert id E (empty rows)."""
    import dataclasses

    from sglang.srt.layers.moe.prism.plan import Tier
    from sglang.srt.layers.moe.prism.tiers import LayerTiers

    def ext_shard(s):
        ro = torch.cat([s.row_off, s.row_off[-1:]])
        return dataclasses.replace(s, row_off=ro)

    def ext_spec(sp):
        if sp is None:
            return None
        return dataclasses.replace(sp, thr=torch.cat([sp.thr, sp.thr[-1:]], 0))

    def ext(obj):
        kw = {}
        for f in dataclasses.fields(obj):
            v = getattr(obj, f.name)
            if f.name in ("gate", "up", "shard"):
                kw[f.name] = ext_shard(v)
            elif f.name in ("gate_spec", "up_spec", "spec"):
                kw[f.name] = ext_spec(v)
            elif f.name == "tier":
                kw[f.name] = ext(v)
        return dataclasses.replace(obj, **kw)

    gu = {t: (ext(r) if t in (Tier.HOT, Tier.WARM) else r) for t, r in tiers.gateup.items()}
    dn = {t: (ext(r) if t in (Tier.HOT, Tier.WARM) else r) for t, r in tiers.down.items()}
    return LayerTiers(gateup=gu, down=dn)


def install_decode_hook(pool: ExpertPool) -> bool:
    """Wrap DecodeCudaGraphRunner.execute so pool.on_decode_step() runs before each replay."""
    try:
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as m
    except Exception:
        logger.warning("[prism] expert pool: decode graph runner not importable; no re-plan hook")
        return False
    cls = m.DecodeCudaGraphRunner
    if getattr(cls.execute, "_prism_pool_hook", False):
        return True
    orig = cls.execute

    def execute(self, forward_batch, *a, **kw):
        pool.on_decode_step()
        return orig(self, forward_batch, *a, **kw)

    execute._prism_pool_hook = True
    cls.execute = execute
    return True


def load_asset(path: str) -> tuple[np.ndarray, np.ndarray]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return (np.asarray(blob["f_prior"], dtype=np.float64), np.asarray(blob["live_bytes"], dtype=np.float64))
