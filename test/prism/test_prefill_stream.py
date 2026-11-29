"""CPU-only contracts for the long-prompt prefill stream (moe/prism/prefill_stream.py).

The GPU path runs the unchanged grouped kernels on staged copies; what can break is the
addressing (expert ranges, restricted tile_off, rebased row_off/blk_off, sliced kidx,
segment placement). These tests emulate the kernels' address arithmetic on CPU tensors
and check that a staged range reads exactly the bytes the in-place path would read.
"""
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.prism.grouping import build_grouping
from sglang.srt.layers.moe.prism.plan import Tier
from sglang.srt.layers.moe.prism.prefill_stream import (
    ALIGN, DOWN, GATEUP, PrefillStreamer, _WarmView, _cold_rebased, _warm_segments,
    _host_row_off, partition_experts, place_segments, rebase_row_off, restrict_tile_off,
)
from sglang.srt.layers.moe.prism.runtime.config import PrismEnvConfig

E = 16
N = 64
TILE = 128


def test_partition_experts_contiguous_and_bounded():
    sizes = [10, 20, 30, 5, 5, 40, 1]
    r = partition_experts(sizes, 50)
    assert r[0][0] == 0 and r[-1][1] == len(sizes)
    assert all(a[1] == b[0] for a, b in zip(r, r[1:]))
    assert all(sum(sizes[a:b]) <= 50 for a, b in r)
    assert partition_experts(sizes, 10**9) == [(0, len(sizes))]
    with pytest.raises(ValueError):
        partition_experts([10, 60], 50)
    assert partition_experts([], 10) == [(0, 0)]


def test_place_segments_keeps_alignment_and_disjoint():
    src = [12345, 7, 4096 * 3 + 17, 0]
    n = [1000, 300, 5, 64]
    dst, total = place_segments(src, n)
    for s, d in zip(src, dst):
        assert (s - d) % ALIGN == 0
    ends = [d + k for d, k in zip(dst, n)]
    assert all(e <= d2 for e, d2 in zip(ends, dst[1:]))
    assert total == ends[-1]


def _kernel_tiles(pair_off, tile_off):
    """The grouped kernels' t -> (expert, first pair) map (prism_grouped_mxfp4.cuh)."""
    po, to = pair_off.tolist(), tile_off.tolist()
    ne = len(po) - 1
    out = set()
    for t in range(to[-1]):
        lo, hi = 0, ne - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if to[mid] <= t:
                lo = mid
            else:
                hi = mid - 1
        p0 = po[lo] + (t - to[lo]) * TILE
        if min(TILE, po[lo + 1] - p0) > 0:
            out.add((lo, p0))
    return out


@pytest.mark.parametrize("m", [3, 300, 2048])
def test_restricted_tile_off_partitions_the_tiles(m):
    g = torch.Generator().manual_seed(m)
    # skewed routing so some experts need several 128-pair tiles
    ids = torch.multinomial(torch.linspace(1, 8, E) ** 2, m * 6, replacement=True, generator=g)
    grouping = build_grouping(ids.view(m, 6), E)
    ref = _kernel_tiles(grouping.pair_off, grouping.tile_off)
    got = set()
    ranges = [(0, 3), (3, 4), (4, 11), (11, E)]
    for e0, e1 in ranges:
        tiles = _kernel_tiles(grouping.pair_off, restrict_tile_off(grouping.tile_off, e0, e1))
        assert all(e0 <= e < e1 for e, _ in tiles)
        assert not (tiles & got)
        got |= tiles
    assert got == ref


def _warm_shard(seed=0, empty_expert=5):
    g = torch.Generator().manual_seed(seed)
    k = [32 * int(v) for v in torch.randint(0, 5, (E,), generator=g)]
    k[empty_expert] = 0
    ro = [0]
    for v in k:
        ro.append(ro[-1] + v)
    R = ro[-1]
    return SimpleNamespace(
        w_flat=torch.randint(0, 255, (R // 2, N), dtype=torch.uint8, generator=g),
        s_flat=torch.randint(0, 255, (R // 32, N), dtype=torch.uint8, generator=g),
        row_off=torch.tensor(ro, dtype=torch.int32),
        k_index=torch.randint(0, 4096, (R,), generator=g).to(torch.uint16),
        fmt=SimpleNamespace(name="mxfp4"))


def _warm_expert_read(codes, scales, row_off, kidx, e):
    """PAIRROW addressing of expert e as the kernel does it (codes + (o0>>1)*N, kidx[o0+..])."""
    o0, o1 = int(row_off[e]), int(row_off[e + 1])
    return (codes.reshape(-1)[(o0 >> 1) * N:(o1 >> 1) * N],
            scales.reshape(-1)[(o0 // 32) * N:(o1 // 32) * N],
            kidx[o0:o1])


def _stage(segs, slot_bytes=1 << 20):
    slot = torch.zeros(slot_bytes, dtype=torch.uint8)
    dst, total = place_segments([s.lo for s in segs], [s.hi - s.lo for s in segs])
    assert total <= slot_bytes
    views = []
    for s, d in zip(segs, dst):
        slot[d:d + s.hi - s.lo].copy_(s.src[s.lo:s.hi])
        views.append(slot[d:d + s.hi - s.lo])
    return views


def test_warm_staged_range_reads_same_bytes():
    sh = _warm_shard()
    ro = _host_row_off(sh)
    for e0, e1 in [(0, 4), (4, 9), (9, E), (5, 6)]:
        views = _stage(_warm_segments(sh, ro, e0, e1))
        wv = _WarmView(sh, ro, e0, e1)
        codes, scales, row_off_r, kidx_r = wv.args(views[0], views[1])
        assert codes.shape == ((ro[e1] - ro[e0]) // 2, N)
        assert kidx_r.numel() == 2 * codes.shape[0] == 32 * scales.shape[0]  # verify_store shape rule
        for e in range(e0, e1):
            a = _warm_expert_read(sh.w_flat, sh.s_flat, sh.row_off, sh.k_index, e)
            b = _warm_expert_read(codes, scales, row_off_r, kidx_r, e)
            for x, y in zip(a, b):
                assert torch.equal(x, y)


def test_rebase_row_off_clamps_outside_range():
    ro = torch.tensor([0, 32, 64, 64, 128], dtype=torch.int32)
    assert rebase_row_off(ro, 32, 64).tolist() == [0, 0, 32, 32, 32]


def _cold_slab(seed=1):
    g = torch.Generator().manual_seed(seed)
    blocks = [64 * int(v) for v in torch.randint(1, 9, (E,), generator=g)]
    off = [0]
    for b in blocks:
        off.append(off[-1] + b)
    slab = torch.randint(0, 255, (off[-1],), dtype=torch.uint8, generator=g)
    return SimpleNamespace(slab=slab, blk_off=torch.tensor(off[:-1], dtype=torch.int64),
                           expert_offsets=tuple(off), layout="kt_tile4",
                           fmt=SimpleNamespace(name="mxfp4"))


def test_cold_staged_range_reads_same_bytes():
    import sglang.srt.layers.moe.prism.prefill_stream as ps

    s = _cold_slab()
    off = s.expert_offsets
    for e0, e1 in [(0, 5), (5, E), (7, 8)]:
        (view,) = _stage([ps._Seg(s.slab, off[e0], off[e1])])
        r = _cold_rebased(s, e0)
        for e in range(e0, e1):
            n = off[e + 1] - off[e]
            b0 = int(r.blk_off[e])
            assert torch.equal(view[b0:b0 + n], s.slab[off[e]:off[e] + n])


def _fake_tiers():
    gate, up, down = _warm_shard(2), _warm_shard(3), _warm_shard(4)
    cg, cu, cd = _cold_slab(5), _cold_slab(6), _cold_slab(7)
    return SimpleNamespace(
        gateup={Tier.WARM: SimpleNamespace(gate=gate, up=up),
                Tier.COLD: SimpleNamespace(gate=(cg,), up=(cu,))},
        down={Tier.WARM: SimpleNamespace(shard=down), Tier.COLD: SimpleNamespace(slabs=(cd,))})


def test_streamer_jobs_cover_all_experts_and_bytes():
    tiers = _fake_tiers()
    st = PrefillStreamer("cpu", buf_bytes=2 * 32768, slots=2)
    assert st.register_layer(0, tiers) and st.register_layer(1, tiers)
    total_src = 0
    for (phase, tier), keys in st._layer_jobs[0].items():
        jobs = [st._jobs[k] for k in keys]
        assert jobs[0].e0 == 0 and jobs[-1].e1 == E
        assert all(a.e1 == b.e0 for a, b in zip(jobs, jobs[1:]))
        assert all(j.nbytes <= st.slot_bytes for j in jobs)
        total_src += sum(sg.hi - sg.lo for j in jobs for sg in j.segs)
    t = tiers
    expect = sum(x.w_flat.numel() + x.s_flat.numel()
                 for x in (t.gateup[Tier.WARM].gate, t.gateup[Tier.WARM].up, t.down[Tier.WARM].shard))
    expect += sum(x.slab.numel() for x in (t.gateup[Tier.COLD].gate[0], t.gateup[Tier.COLD].up[0],
                                            t.down[Tier.COLD].slabs[0]))
    assert total_src == expect   # every byte crosses PCIe exactly once per pass
    # static order: layer 0 WARM-gu, COLD-gu, WARM-dn, COLD-dn, then layer 1
    last0 = st._layer_jobs[0][(DOWN, Tier.COLD)][-1]
    assert st._succ[last0] == st._layer_jobs[1][(GATEUP, Tier.WARM)][0]
    assert st._succ[st._layer_jobs[0][(GATEUP, Tier.WARM)][-1]] == st._layer_jobs[0][(GATEUP, Tier.COLD)][0]


def test_streamer_rejects_unsupported_layers():
    tiers = _fake_tiers()
    tiers.down[Tier.WARM].shard.fmt = SimpleNamespace(name="bf16")
    st = PrefillStreamer("cpu", buf_bytes=1 << 20)
    assert not st.register_layer(0, tiers)
    assert not st.has_layer(0)
    tiny = PrefillStreamer("cpu", buf_bytes=2 * 1024)   # an expert does not fit a slot
    assert not tiny.register_layer(0, _fake_tiers())
    with pytest.raises(ValueError):
        PrefillStreamer("cpu", 1 << 20, slots=1)


def test_env_config():
    c = PrismEnvConfig({})
    assert not c.prefill_stream
    assert c.prefill_stream_min_tokens == 2048
    assert c.prefill_stream_buf_bytes == 1024 << 20 and c.prefill_stream_slots == 2
    c = PrismEnvConfig({"SGLANG_PRISM_PREFILL_STREAM": "1",
                        "SGLANG_PRISM_PREFILL_STREAM_MIN_TOKENS": "4096",
                        "SGLANG_PRISM_PREFILL_STREAM_BUF_MB": "512",
                        "SGLANG_PRISM_PREFILL_STREAM_SLOTS": "3"})
    assert c.prefill_stream and c.prefill_stream_min_tokens == 4096
    assert c.prefill_stream_buf_bytes == 512 << 20 and c.prefill_stream_slots == 3
