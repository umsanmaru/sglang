"""expert_pool — CPU unit tests (no kernels): solver, slot bookkeeping, remap, kt masks,
migration job/apply, loader-layout equivalence, dummy-expert tier extension, env config."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sglang.srt.layers.moe.prism import expert_pool as xp
from sglang.srt.layers.moe.prism import route_analysis as ra
from sglang.srt.layers.moe.prism.runtime.config import PrismEnvConfig

L, E, K, H, I = 3, 8, 2, 64, 32


def _rand_expert(g):
    out = {}
    for p in xp.PROJS:
        n = H if p == "down" else I
        k = I if p == "down" else H
        out[p] = (torch.randint(0, 255, (k // 2, n), generator=g, dtype=torch.uint8),
                  torch.randint(100, 140, (k // 32, n), generator=g, dtype=torch.uint8))
    return out


class FakeReader:
    def __init__(self, seed=0):
        self.cache = {}
        self.g = torch.Generator().manual_seed(seed)
        self.reads = 0

    def expert(self, l, e):
        self.reads += 1
        if (l, e) not in self.cache:
            self.cache[(l, e)] = _rand_expert(self.g)
        return self.cache[(l, e)]


def _pool(slots=4, staging=8, prior=None):
    prior = prior if prior is not None else np.tile(np.linspace(1, 0.1, E), (L, 1)) * K / E
    live = np.ones((L, E))
    return xp.ExpertPool(L, E, K, H, I, slots, "cpu", prior=prior, live_bytes=live, n0=10,
                         staging_slots=staging, reader=FakeReader())


def test_geometry_and_slot_bytes():
    geo = xp.PoolGeometry(4096, 2048)
    # DSV4: 3 proj x 4096*2048 params x 4.25 bit
    assert geo.slot_bytes() == (2048 + 128) * 2048 * 2 + (1024 + 64) * 4096
    assert xp.ExpertPool.slots_for_bytes(4096, 2048, 18e9) == int(18e9 // geo.slot_bytes())


def test_pick_and_estimate():
    v = np.array([[1, 5, 3], [4, 2, 6]], float)
    assert list(xp.pick_experts(v, 3)) == [1, 3, 5]
    prior = np.full((1, 2), 0.5)
    f = xp.estimate_freq(prior, 10, np.array([[30.0, 0]]), 30, np.array([[10.0, 0]]), 10)
    assert np.allclose(f, [[(5 + 40) / 50, 5 / 50]])


def test_initial_fill_remap_and_masks():
    pool = _pool(slots=4)
    sel = pool.initial_selection()
    assert len(sel) == 4                      # highest prior: expert 0 (then 1) of each layer
    assert set(int(i % E) for i in sel) <= {0, 1}
    r = FakeReader(1)
    filled = sum(pool.fill_layer(l, lambda e, l=l: r.expert(l, e)) for l in range(L))
    assert filled == 4 and not pool.free
    l0 = pool.initial_layer_experts(0)
    slot = int(pool.slot_of_host[0, l0[0]])
    c = r.expert(0, l0[0])["gate"][0]
    assert torch.equal(pool.codes["gate"][slot * (H // 2):(slot + 1) * (H // 2)], c)
    assert int(pool.masks[0][l0[0]]) == 1 and int(pool.masks[0][7]) == 0
    ids = torch.tensor([[l0[0], 7]])
    static, pid = pool.remap(0, ids)
    assert static.tolist() == [[E, 7]] and pid.tolist() == [[slot, pool.S]]
    # prefill: masks zeroed, then restored
    pool.masks_off(0)
    assert int(pool.masks[0].sum()) == 0 and pool._turn_flag
    pool.masks_on(0)
    assert int(pool.masks[0][l0[0]]) == 1


def test_row_off_and_dummy_slot():
    pool = _pool(slots=3)
    ro = pool.row_off["gate"]
    assert ro.tolist() == [0, H, 2 * H, 3 * H, 3 * H]       # dummy slot S has no rows
    assert pool.kidx["down"].numel() == 3 * I and int(pool.kidx["down"][I]) == 0


def test_job_migrates_toward_observed_routing():
    pool = _pool(slots=3, staging=2)
    for l in range(L):
        pool.fill_layer(l, lambda e, l=l: pool.reader.expert(l, e))
    before = {o for o in pool.owner}
    # session routes heavily to expert 6 of layer 2 and expert 5 of layer 1
    d = np.zeros((L, E)); d[:, 6] = 0; d[2, 6] = 400; d[1, 5] = 400
    d[:, 0] += 100; d[:, 3] += 100                            # per-layer sums equal (k picks)
    d[0, 2] += 400; d[1, 2] += 0; d[2, 2] += 0
    p = np.zeros((L, E))
    job = pool.start_job(d, p, sync=True)
    assert job.error is None and len(job.adds) == 2           # staging-capped
    row = pool.apply_job(job)
    assert row["adds"] == 2 and row["bytes"] == 2 * pool.geo.slot_bytes()
    owners = {o for o in pool.owner}
    assert (2, 6) in owners or (1, 5) in owners or (0, 2) in owners
    assert owners != before
    # invariants: every owner's table entry points back; masks mirror ownership
    for s, o in enumerate(pool.owner):
        assert int(pool.slot_of_host[o]) == s and int(pool.masks[o[0]][o[1]]) == 1
    assert int(sum(m.sum() for m in pool.masks)) == pool.S
    assert int((pool.slot_of_host < pool.S).sum()) == pool.S
    # migrated slot bytes are the reader's
    for s, l, e, _ in job.adds:
        c = pool.reader.expert(l, e)["down"][0]
        assert torch.equal(pool.codes["down"][s * (I // 2):(s + 1) * (I // 2)], c)


def test_on_decode_step_turn_flow():
    pool = _pool(slots=2, staging=4)
    for l in range(L):
        pool.fill_layer(l, lambda e, l=l: pool.reader.expert(l, e))

    class Rec:
        route = torch.zeros(L, E, dtype=torch.int64)
        route_prefill = torch.zeros(L, E, dtype=torch.int64)
    rec = Rec()
    rec.route[:, 7] = 50; rec.route[:, 6] = 50
    pool.recorder = rec
    pool.on_decode_step()                     # no turn yet -> nothing
    assert pool._job is None
    pool.masks_off(0); pool.masks_on(0)       # a prefill happened
    pool.on_decode_step()                     # starts the job (thread)
    job = pool._job
    assert job is not None
    job.done.wait(10)
    pool.on_decode_step()                     # applies it
    assert pool._job is None and pool.stats and pool.stats[-1]["adds"] >= 1


def test_expert_rows_matches_loader_gather():
    """pool slot layout == the loader's full-K band gather (store_formats.mxfp4.gather)."""
    from sglang.srt.layers.moe.prism.formats import MXFP4
    from sglang.srt.layers.moe.prism.index import TierIndex
    from sglang.srt.layers.moe.prism.store_formats.base import ProjSource

    g = torch.Generator().manual_seed(3)
    n, k = 32, 64
    w = torch.randint(-128, 127, (2, n, k // 2), generator=g, dtype=torch.int8)
    sc = torch.ldexp(torch.ones(2, n, k // 32), torch.randint(-3, 3, (2, n, k // 32), generator=g))
    src = ProjSource(w=w.view(torch.uint8), scales=sc)
    ti = TierIndex(row_off=torch.tensor([0, k, 2 * k], dtype=torch.int32),
                   idx=torch.arange(k).repeat(2).to(torch.int32), contiguous=True)
    codes, scales = MXFP4.gather(src, ti, k, 0)
    c1, s1 = xp.expert_rows(w[1], sc[1])
    assert torch.equal(codes[k // 2:], c1) and torch.equal(scales[k // 32:], s1)


def test_extend_for_dummy_appends_empty_expert():
    from sglang.srt.layers.moe.prism.formats import MXFP4
    from sglang.srt.layers.moe.prism.plan import Tier
    from sglang.srt.layers.moe.prism.tiers import (
        LayerTiers, PinnedDirectTier, SparsePinnedGateUp, SparseSpec,
    )
    from sglang.srt.layers.moe.prism.weights import TierShard

    def sh():
        return TierShard(w_flat=torch.zeros(8, 16, dtype=torch.uint8),
                         row_off=torch.tensor([0, 4, 16], dtype=torch.int32),
                         k_index=torch.zeros(16, dtype=torch.int16).to(torch.uint16), contiguous=False,
                         fmt=MXFP4, s_flat=torch.zeros(1, 16, dtype=torch.uint8))
    spec = SparseSpec(a=None, c=None, thr=torch.rand(2, 5), p=.5, lam=1., pmax=.9, grid=.005,
                      ng=5, renorm_it=3)
    t = LayerTiers(gateup={Tier.WARM: SparsePinnedGateUp(sh(), sh(), spec, spec)},
                   down={Tier.WARM: PinnedDirectTier(sh())})
    x = xp.extend_for_dummy(t)
    gu = x.gateup[Tier.WARM]
    assert gu.gate.row_off.tolist() == [0, 4, 16, 16] and gu.up.row_off.tolist() == [0, 4, 16, 16]
    assert gu.gate_spec.thr.shape == (3, 5) and torch.equal(gu.gate_spec.thr[2], spec.thr[1])
    assert x.down[Tier.WARM].shard.row_off.tolist() == [0, 4, 16, 16]
    assert t.down[Tier.WARM].shard.row_off.tolist() == [0, 4, 16]   # original untouched


def test_demote_hot_and_pool_asset():
    raw = {"overrides": [{"layer": 0, "expert": 0,
                          "gate": {"bands": [[0, 32, "cold"], [32, 64, "hot"], [64, 96, "warm"]]},
                          "up": {"bands": [[0, 96, "hot"]]},
                          "down": {"bands": [[0, 32, "warm"], [32, 64, "hot"]]}}]}
    out = ra.demote_hot(raw)
    ov = out["overrides"][0]
    assert ov["gate"]["bands"] == [[0, 32, "cold"], [32, 96, "warm"]]
    assert ov["up"]["bands"] == [[0, 96, "warm"]] and ov["down"]["bands"] == [[0, 64, "warm"]]
    assert raw["overrides"][0]["up"]["bands"] == [[0, 96, "hot"]]


def test_env_config_pool():
    c = PrismEnvConfig({})
    assert c.pool_gb == 0 and c.pool_replan and c.pool_staging_slots == 128
    c = PrismEnvConfig({"SGLANG_PRISM_POOL_GB": "18", "SGLANG_PRISM_POOL_REPLAN": "0",
                        "SGLANG_PRISM_POOL_ASSET": "/a.pt", "SGLANG_PRISM_POOL_CKPT": "/m"})
    assert c.pool_gb == 18.0 and not c.pool_replan and c.pool_asset == "/a.pt" and c.pool_ckpt == "/m"
