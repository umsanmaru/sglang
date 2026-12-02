"""Long-prompt prefill: stage warm/cold expert weights in VRAM, layer by layer.

Why. For M >= grouped_min_m the GPU already computes warm and cold (mxfp4 default,
`Mxfp4Format.default_cold_gpu_min_m`), but it reads the pinned/host-registered stores
**in place over UVA** from inside the grouped GEMM. Every (expert, 128-pair token tile,
128-col tile) block re-reads its W tile over PCIe, so an expert with more than 128 routed
pairs crosses PCIe once per token tile. With 2048-token chunks that is mostly one read,
but chunks are where the cost sits: a DeepSeek-V4-Flash 22 GB plan reads ~133 GB of
warm+cold per chunk (~2.5 s at ~53 GB/s), and an 8192-token prompt pays it 4 times.
Larger chunks only help if the weights cross PCIe **once per layer per chunk**, which is
what this module does: copy (cudaMemcpyAsync, DMA) each layer's warm/cold bytes into a
small VRAM ring, double buffered against the GEMMs, then run the *same* grouped kernels
with device pointers. Same bytes, same kernels, same tiles -> bit-identical partials.

Granularity. A job is (layer, phase, tier, node, contiguous expert range). Expert ranges
are cut so one job fits one ring slot (`partition_experts`); the kernels see a range
through a restricted `tile_off` (other experts get zero tiles), a rebased `row_off`
plus sliced `k_index` (warm, PAIRROW) or a rebased `blk_off` (cold, kt slab). Copies are
issued on a dedicated stream in a static order (layer, WARM-gu, COLD-gu, WARM-dn, COLD-dn)
so the next job's copy overlaps the current job's GEMM; the last job of a layer prefetches
the first job of the next layer (overlapping attention).

Scope: mxfp4 stores (row-major warm + kt fp4/tile4 cold). Layers it cannot stage (bf16
warm-kt, an expert larger than a slot, ...) keep the in-place path. Gated by
SGLANG_PRISM_PREFILL_STREAM=1 (runtime/config.py); default behaviour is unchanged.

Pure planning helpers (`partition_experts`, `place_segments`, `restrict_tile_off`,
`rebase_row_off`) have no CUDA dependency and are unit-tested on CPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, is_dataclass, replace
from types import SimpleNamespace
from typing import Callable, Optional, Sequence

import torch

from sglang.srt.layers.moe.prism.grouping import Grouping
from sglang.srt.layers.moe.prism.plan import Tier

logger = logging.getLogger(__name__)

ALIGN = 256  # staged segment keeps its source address modulo this (kernels assume 16/64 B)
GATEUP = "gateup"
DOWN = "down"
_PHASE_ORDER = ((GATEUP, Tier.WARM), (GATEUP, Tier.COLD), (DOWN, Tier.WARM), (DOWN, Tier.COLD))


# ─── pure planning helpers (CPU-testable) ────────────────────────────────────
def partition_experts(sizes: Sequence[int], capacity: int,
                      per_job_overhead: int = 0) -> list[tuple[int, int]]:
    """Greedy contiguous expert ranges [e0, e1) whose byte sum (+ overhead) fits `capacity`.
    Raises ValueError if a single expert does not fit."""
    out: list[tuple[int, int]] = []
    e0, acc = 0, per_job_overhead
    for e, s in enumerate(sizes):
        if s + per_job_overhead > capacity:
            raise ValueError(f"expert {e} needs {s + per_job_overhead} B > slot capacity {capacity} B")
        if acc + s > capacity and e > e0:
            out.append((e0, e))
            e0, acc = e, per_job_overhead
        acc += s
    if len(sizes) > e0 or not out:
        out.append((e0, len(sizes)))
    return out


def place_segments(src_offsets: Sequence[int], nbytes: Sequence[int],
                   align: int = ALIGN) -> tuple[list[int], int]:
    """Destination offsets for segments packed into one slot, each congruent to its source
    offset modulo `align` (so kernel alignment assumptions about the source hold). Returns
    (dst_offsets, total_bytes)."""
    dst, cur = [], 0
    for so, n in zip(src_offsets, nbytes):
        pad = (so - cur) % align
        cur += pad
        dst.append(cur)
        cur += n
    return dst, cur


def restrict_tile_off(tile_off: torch.Tensor, e0: int, e1: int) -> torch.Tensor:
    """tile_off [E+1] -> the same tiles for experts in [e0, e1) only, re-based to start at 0;
    every other expert gets an empty tile range. Device ops only (no host sync)."""
    r = tile_off - tile_off[e0:e0 + 1]
    r = r.clamp_(min=0)
    return torch.minimum(r, r[e1:e1 + 1])


def rebase_row_off(row_off: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
    """row_off [E+1] (k units) re-based to a staged row window [r0, r1)."""
    return (row_off.to(torch.int64) - r0).clamp_(0, r1 - r0).to(torch.int32)


def restrict_grouping(g: Grouping, e0: int, e1: int) -> Grouping:
    return Grouping(pair_sorted=g.pair_sorted, pair_off=g.pair_off,
                    tile_off=restrict_tile_off(g.tile_off, e0, e1), tile_m=g.tile_m)


# ─── jobs ────────────────────────────────────────────────────────────────────
@dataclass
class _Seg:
    src: torch.Tensor      # 1-D u8 host view (pinned or cudaHostRegister'ed), whole store
    lo: int                # byte range [lo, hi) of src
    hi: int
    dst: int = 0           # byte offset inside the slot (place_segments)


@dataclass
class _Job:
    key: tuple             # (layer, phase, tier, idx)
    e0: int
    e1: int
    segs: list
    # run(views, x2d, grouping_r, out3d, stream, inter) — views[i] is segs[i] staged (1-D u8)
    run: Callable = field(repr=False, default=None)

    @property
    def nbytes(self) -> int:
        return place_segments([s.lo for s in self.segs], [s.hi - s.lo for s in self.segs])[1]


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


def _host_row_off(shard) -> list[int]:
    return [int(v) for v in shard.row_off.cpu().tolist()]


def _warm_segments(shard, ro: list[int], e0: int, e1: int) -> list[_Seg]:
    n = int(shard.w_flat.shape[-1])
    r0, r1 = ro[e0], ro[e1]
    return [_Seg(_u8(shard.w_flat), r0 // 2 * n, r1 // 2 * n),
            _Seg(_u8(shard.s_flat), r0 // 32 * n, r1 // 32 * n)]


def _warm_expert_bytes(shard, ro: list[int]) -> list[int]:
    n = int(shard.w_flat.shape[-1])
    return [(ro[e + 1] - ro[e]) // 2 * n + (ro[e + 1] - ro[e]) // 32 * n for e in range(len(ro) - 1)]


class _WarmView:
    """Staged warm shard window: codes/scales device views + rebased row_off + sliced kidx."""

    def __init__(self, shard, ro, e0, e1):
        self.n = int(shard.w_flat.shape[-1])
        self.r0, self.r1 = ro[e0], ro[e1]
        self.row_off = rebase_row_off(shard.row_off, self.r0, self.r1)
        self.kidx = shard.k_index[self.r0:self.r1]
        self.fmt = shard.fmt

    def args(self, codes_u8, scales_u8):
        rows = self.r1 - self.r0
        return (codes_u8[: rows // 2 * self.n].view(rows // 2, self.n),
                scales_u8[: rows // 32 * self.n].view(rows // 32, self.n),
                self.row_off, self.kidx)


def _with(obj, **kw):
    """dataclasses.replace for ColdSlab; a plain copy for duck-typed test doubles."""
    return replace(obj, **kw) if is_dataclass(obj) else SimpleNamespace(**{**vars(obj), **kw})


def _cold_rebased(slab, e0: int) -> object:
    off = slab.expert_offsets
    return _with(slab, blk_off=slab.blk_off - int(off[e0]))


# ─── streamer ────────────────────────────────────────────────────────────────
class PrefillStreamer:
    """VRAM ring of `slots` slots, `buf_bytes` in total; static job order across layers."""

    def __init__(self, device, buf_bytes: int, slots: int = 2):
        if slots < 2:
            raise ValueError("prefill stream needs at least 2 slots (double buffering)")
        self.device = torch.device(device)
        self.slots = int(slots)
        self.slot_bytes = (int(buf_bytes) // self.slots) // ALIGN * ALIGN
        self._jobs: dict[tuple, _Job] = {}
        self._layer_jobs: dict[int, dict] = {}   # layer -> {(phase, tier): [keys]}
        self._succ: dict[tuple, tuple] = {}
        self._buf: Optional[torch.Tensor] = None
        self._failed = False
        self._slot_job: list = [None] * self.slots
        self._slot_of: dict[tuple, int] = {}
        self._next_slot = 0
        self._copy_stream = None
        self._ready = []
        self._release = []
        self._released_once = [False] * self.slots
        self._gcache: dict = {}
        self.bytes_staged = 0                    # host counter (phase-B verification)
        self._logged = False

    # ── registration ──
    def register_layer(self, layer_idx: int, tiers) -> bool:
        """Build this layer's jobs from its LayerTiers. False = layer keeps the in-place path."""
        try:
            jobs = self._build_jobs(layer_idx, tiers)
        except (ValueError, AttributeError, TypeError) as exc:
            logger.info("[prism] prefill stream: layer %d not staged (%s)", layer_idx, exc)
            return False
        if not jobs:
            return False
        per = {}
        for j in jobs:
            self._jobs[j.key] = j
            per.setdefault((j.key[1], j.key[2]), []).append(j.key)
        self._layer_jobs[layer_idx] = per
        self._rebuild_order()
        if layer_idx == 0 or len(self._layer_jobs) == 1:
            logger.info("[prism] prefill stream: layer %d -> %d jobs, %.2f GB staged per pass, "
                        "slot %.0f MB x %d", layer_idx, len(jobs),
                        sum(j.nbytes for j in jobs) / 1e9, self.slot_bytes / 1e6, self.slots)
        return True

    def _rebuild_order(self) -> None:
        order = []
        for layer in sorted(self._layer_jobs):
            per = self._layer_jobs[layer]
            for ph in _PHASE_ORDER:
                order.extend(per.get(ph, ()))
        self._succ = {a: b for a, b in zip(order, order[1:])}

    def _build_jobs(self, layer_idx: int, tiers) -> list[_Job]:
        jobs: list[_Job] = []
        cap = self.slot_bytes
        for phase, tier in _PHASE_ORDER:
            runner = (tiers.gateup if phase == GATEUP else tiers.down).get(tier)
            if runner is None:
                continue
            if tier is Tier.WARM:
                built = self._warm_jobs(layer_idx, phase, runner, cap)
            else:
                built = self._cold_jobs(layer_idx, phase, runner, cap)
            jobs.extend(built)
        return jobs

    def _warm_jobs(self, layer, phase, runner, cap) -> list[_Job]:
        # (shard, out_col_off) pairs: fused gate+up, single side, or down.
        if phase == GATEUP:
            if hasattr(runner, "gate") and hasattr(runner, "up") and hasattr(runner.gate, "w_flat"):
                parts = [(runner.gate, 0), (runner.up, None)]
            elif hasattr(runner, "tier") and hasattr(runner.tier, "shard"):
                parts = [(runner.tier.shard, runner.col_off)]
            else:
                raise TypeError(f"unsupported warm gateup runner {type(runner).__name__}")
        else:
            if not hasattr(runner, "shard"):
                raise TypeError(f"unsupported warm down runner {type(runner).__name__}")
            parts = [(runner.shard, 0)]
        for sh, _ in parts:
            if sh.fmt.name != "mxfp4" or sh.s_flat is None:
                raise ValueError(f"warm store format {sh.fmt.name} is not staged")
        ros = [_host_row_off(sh) for sh, _ in parts]
        E = len(ros[0]) - 1
        sizes = [sum(_warm_expert_bytes(sh, ro)[e] for (sh, _), ro in zip(parts, ros)) for e in range(E)]
        out = []
        for idx, (e0, e1) in enumerate(partition_experts(sizes, cap, per_job_overhead=4 * ALIGN)):
            segs = [s for (sh, _), ro in zip(parts, ros) for s in _warm_segments(sh, ro, e0, e1)]
            views = [_WarmView(sh, ro, e0, e1) for (sh, _), ro in zip(parts, ros)]
            out.append(_Job((layer, phase, Tier.WARM, idx), e0, e1, segs,
                            run=self._warm_runner(phase, parts, views)))
        return out

    @staticmethod
    def _warm_runner(phase, parts, views):
        fmt = views[0].fmt
        if phase == GATEUP and len(parts) == 2:
            def run(st, x2d, g, out3d, stream, inter):
                fmt.grouped_gateup()(x2d, g, *views[0].args(st[0], st[1]), *views[1].args(st[2], st[3]),
                                     out3d, 0, inter, False, stream, 0, 0, on_device=True)
            return run
        col = parts[0][1]
        is_pair = phase == DOWN

        def run(st, x2d, g, out3d, stream, inter):
            fmt.grouped()(x2d, g, *views[0].args(st[0], st[1]), out3d, col, is_pair, stream, 0, 0,
                          on_device=True)
        return run

    def _cold_jobs(self, layer, phase, runner, cap) -> list[_Job]:
        if phase == GATEUP:
            if not (hasattr(runner, "gate") and hasattr(runner, "up")):
                raise TypeError(f"unsupported cold gateup runner {type(runner).__name__}")
            groups = [(g, u) for g, u in zip(runner.gate, runner.up)]
        else:
            if not hasattr(runner, "slabs"):
                raise TypeError(f"unsupported cold down runner {type(runner).__name__}")
            groups = [(s,) for s in runner.slabs]
        out = []
        idx = 0
        for grp in groups:
            for s in grp:
                if getattr(s.fmt, "name", None) != "mxfp4" or s.layout not in ("kt_fp4", "kt_tile4"):
                    raise ValueError(f"cold slab {getattr(s.fmt, 'name', '?')}/{s.layout} is not staged")
                if len(s.expert_offsets) < 2:
                    raise ValueError("cold slab has no expert offset table")
            offs = [s.expert_offsets for s in grp]
            E = len(offs[0]) - 1
            sizes = [sum(int(o[e + 1]) - int(o[e]) for o in offs) for e in range(E)]
            for e0, e1 in partition_experts(sizes, cap, per_job_overhead=2 * ALIGN):
                segs = [_Seg(_u8(s.slab), int(s.expert_offsets[e0]), int(s.expert_offsets[e1])) for s in grp]
                rebased = [_cold_rebased(s, e0) for s in grp]
                out.append(_Job((layer, phase, Tier.COLD, idx), e0, e1, segs,
                                run=self._cold_runner(phase, rebased)))
                idx += 1
        return out

    @staticmethod
    def _cold_runner(phase, rebased):
        if phase == GATEUP:
            g0, u0 = rebased

            def run(st, x2d, g, out3d, stream, inter):
                g0.fmt.grouped_cold_gateup()(x2d, g, _with(g0, slab=st[0]), _with(u0, slab=st[1]),
                                             out3d, 0, inter, False, stream, 0, 0)
            return run
        (d0,) = rebased

        def run(st, x2d, g, out3d, stream, inter):
            d0.fmt.grouped_cold()(x2d, g, _with(d0, slab=st[0]), out3d, 0, True, stream, 0, 0)
        return run

    # ── runtime ──
    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._layer_jobs

    def ready(self) -> bool:
        """Lazily allocate the ring; on OOM disable streaming for good (in-place path stays)."""
        if self._buf is not None:
            return True
        if self._failed:
            return False
        try:
            self._buf = torch.empty(self.slot_bytes * self.slots, dtype=torch.uint8, device=self.device)
        except torch.cuda.OutOfMemoryError:
            self._failed = True
            logger.warning("[prism] prefill stream: cannot allocate %.0f MB staging ring; "
                           "keeping in-place UVA prefill", self.slot_bytes * self.slots / 1e6)
            return False
        self._copy_stream = torch.cuda.Stream(device=self.device)
        # The ring comes from the caching allocator on the current stream: it may reuse blocks
        # just freed by still-running kernels of that stream. The copy stream writes the ring,
        # so it must start behind them (found by the GPU parity test: a ring allocated right
        # after another forward got its first staged job overwritten by that forward's output).
        self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        self._buf.record_stream(self._copy_stream)
        self._ready = [torch.cuda.Event() for _ in range(self.slots)]
        self._release = [torch.cuda.Event() for _ in range(self.slots)]
        logger.info("[prism] prefill stream: staging ring %.0f MB allocated (%d slots)",
                    self.slot_bytes * self.slots / 1e6, self.slots)
        return True

    def _slot_view(self, s: int) -> torch.Tensor:
        return self._buf[s * self.slot_bytes:(s + 1) * self.slot_bytes]

    def _stage(self, key: tuple, avoid: Optional[int] = None) -> int:
        s = self._next_slot
        if s == avoid:
            s = (s + 1) % self.slots
        self._next_slot = (s + 1) % self.slots
        old = self._slot_job[s]
        if old is not None:
            self._slot_of.pop(old, None)
        job = self._jobs[key]
        dsts, total = place_segments([g.lo for g in job.segs], [g.hi - g.lo for g in job.segs])
        if total > self.slot_bytes:
            raise RuntimeError(f"prefill stream job {key} needs {total} B > slot {self.slot_bytes} B")
        view = self._slot_view(s)
        with torch.cuda.stream(self._copy_stream):
            if self._released_once[s]:
                self._copy_stream.wait_event(self._release[s])
            for g, d in zip(job.segs, dsts):
                g.dst = d
                if g.hi > g.lo:
                    view[d:d + g.hi - g.lo].copy_(g.src[g.lo:g.hi], non_blocking=True)
            self._ready[s].record(self._copy_stream)
        self._slot_job[s] = key
        self._slot_of[key] = s
        self.bytes_staged += total
        return s

    def _restricted(self, grouping: Grouping, e0: int, e1: int) -> Grouping:
        if self._gcache.get("g") is not grouping:
            self._gcache = {"g": grouping}
        k = (e0, e1)
        r = self._gcache.get(k)
        if r is None:
            r = restrict_grouping(grouping, e0, e1)
            self._gcache[k] = r
        return r

    def run(self, layer_idx: int, phase: str, tier: Tier, x2d: torch.Tensor,
            grouping: Grouping, out3d: torch.Tensor, inter: int = 0) -> None:
        """Compute this (layer, phase, tier) partial into out3d from staged weights, on the
        current stream (the executor's warm side stream or main)."""
        if not self._logged:
            logger.info("[prism] prefill stream active (M=%d)", x2d.shape[0] if phase == GATEUP
                        else x2d.shape[0] // max(1, out3d.shape[1]))
            self._logged = True
        stream = torch.cuda.current_stream()
        for key in self._layer_jobs[layer_idx].get((phase, tier), ()):
            s = self._slot_of.get(key)
            if s is None:
                s = self._stage(key)
            nxt = self._succ.get(key)
            if nxt is not None and nxt not in self._slot_of:
                self._stage(nxt, avoid=s)
            job = self._jobs[key]
            stream.wait_event(self._ready[s])
            view = self._slot_view(s)
            staged = [view[g.dst:g.dst + (g.hi - g.lo)] for g in job.segs]
            job.run(staged, x2d, self._restricted(grouping, job.e0, job.e1), out3d, stream, inter)
            self._release[s].record(stream)
            self._released_once[s] = True
            # consumed: a later forward must re-stage it (prefetch may target this slot now)
            self._slot_of.pop(key, None)
            self._slot_job[s] = None
