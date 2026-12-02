"""turn_replan — CPU unit tests (no kernels): incremental v4 solve, target/caps, job + apply
(arena layout, row_off/k_index, staged data), score-table poison/restore (row-level skip), env config."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.layers.moe.prism import turn_replan as tr
from sglang.srt.layers.moe.prism.plan import Proj, Tier
from sglang.srt.layers.moe.prism.runtime.config import PrismEnvConfig

L, E, TOPK, H, I = 3, 8, 2, 128, 64          # gate/up K=128 -> 4 blocks, down K=64 -> 2 blocks
P = tr.PROJS
K = {"gate": H, "up": H, "down": I}
N = {"gate": I, "up": I, "down": H}


def _asset(tmp_path, seed=0):
    """Synthetic planner dump: per region configs h_hot = 0..K step 32, lat falling with h_hot."""
    rng = np.random.default_rng(seed)
    lat, pers, reg, hh, hw, rl, re_, rp = [], [], [], [], [], [], [], []
    f_old = rng.dirichlet(np.ones(E), size=L) * TOPK
    i = 0
    for l in range(L):
        for e in range(E):
            for pi, p in enumerate(P):
                rl.append(l); re_.append(e); rp.append(pi)
                for h in range(0, K[p] + 1, 32):
                    hh.append(h); hw.append(0)
                    lat.append(f_old[l, e] * (K[p] - h + 8) * 10.0)
                    pers.append(h * N[p] * 0.53125)
                    reg.append(i)
                i += 1
    budget = 0.3 * sum(K[p] * N[p] * 0.53125 for p in P) * L * E
    arrs = {}
    for p in P:
        nb = K[p] // 32
        q = rng.random((L, E, nb)).astype(np.float32)
        arrs[f"qblk_{p}"] = q.astype(np.float16)
        arrs[f"order_{p}"] = np.argsort(-q, axis=-1, kind="stable").astype(np.uint8)
        t = np.full((L, E, nb), 2, np.uint8)
        t[..., 0] = 0                                  # first block hot in the base
        t[..., 1] = 1                                  # second warm
        arrs[f"tier_{p}"] = t
    path = tmp_path / "asset.npz"
    np.savez(path, lat=np.array(lat), pers=np.array(pers), reg=np.array(reg, np.int32), hh=np.array(hh, np.int32),
             hw=np.array(hw, np.int32), r_layer=np.array(rl, np.int16), r_expert=np.array(re_, np.int16),
             r_proj=np.array(rp, np.int8), f_old=f_old, budget=np.array(budget), pinned=np.array(0.0), **arrs)
    return str(path), f_old


class FakeReader:
    def __init__(self):
        self.data = {}
        self.calls = 0

    def blocks(self, l, e, p, blks):
        self.calls += 1
        out_c, out_s = [], []
        for b in blks:
            key = (l, e, p, b)
            if key not in self.data:
                g = torch.Generator().manual_seed(hash(key) % (2 ** 31))
                self.data[key] = (torch.randint(0, 255, (tr.CODE_ROWS, N[p]), generator=g, dtype=torch.uint8),
                                  torch.randint(100, 140, (1, N[p]), generator=g, dtype=torch.uint8))
            out_c.append(self.data[key][0]); out_s.append(self.data[key][1])
        return torch.stack(out_c), torch.stack(out_s)


def _store_index(l, tier_code, base):
    """(row_off, k_index[, real]) for the static tier rows of tier_code, experts in order, blocks ascending."""
    out = {}
    for p in P:
        ro = [0]; ki = []
        for e in range(E):
            for b in np.nonzero(base[p][l, e] == tier_code)[0]:
                ki.extend(range(b * 32, b * 32 + 32))
            ro.append(len(ki))
        out[p] = (np.array(ro, np.int64), np.array(ki, np.int64))
    return out


def settings(**env):
    """ReplanSettings from SGLANG_PRISM_REPLAN_<key>=<value> pairs, parsed by runtime/config.py."""
    return PrismEnvConfig({f"SGLANG_PRISM_REPLAN_{k}": str(v) for k, v in env.items()}).replan_settings()


def _replanner(tmp_path, gb_frac=0.5, settings=None, on_fatal=None):
    path, f_old = _asset(tmp_path)
    blk_bytes = sum(tr.CODE_ROWS * N[p] + N[p] for p in P)
    rp = tr.TurnReplanner(path, None, "cpu", budget_bytes=gb_frac * L * 3 * blk_bytes, num_layers=L,
                          num_experts=E, top_k=TOPK, hidden=H, inter=I, n0=64, settings=settings,
                          on_fatal=on_fatal)
    rp.reader = FakeReader()
    base = rp.base_tier
    tables = {}
    for l in range(L):
        warm, cold = _store_index(l, 1, base), _store_index(l, 2, base)
        wa = {p: torch.rand(int(warm[p][0][-1])) + 0.5 for p in P}
        ct = {p: torch.rand(int(cold[p][0][-1]) + 8) + 0.5 for p in P}      # +8: kt padding at the end
        tables[l] = (wa, ct)
        rp.arenas[l] = {p: tr._ProjArena(cap=rp.cap[p], n=N[p],
                                         codes=torch.zeros(rp.cap[p] * tr.CODE_ROWS, N[p], dtype=torch.uint8),
                                         scales=torch.zeros(rp.cap[p], N[p], dtype=torch.uint8),
                                         row_off=torch.zeros(E + 1, dtype=torch.int32),
                                         k_index=torch.zeros(rp.cap[p] * 32, dtype=torch.int32).to(torch.uint16))
                        for p in P}
        rp.handles[l] = tr._LayerHandles(
            warm_spec_a=wa, warm_index={p: warm[p] for p in P}, cold_table=ct,
            cold_index={p: (cold[p][0], cold[p][1], np.diff(cold[p][0])) for p in P})
    return rp, tables, f_old


def test_estimate_freq_sums_to_topk():
    prior = np.full((L, E), TOPK / E)
    d = np.zeros((L, E)); d[:, 0] = 10
    f = tr.estimate_freq(prior, 16, d, 10 / TOPK * TOPK, np.zeros((L, E)), 0, TOPK)
    assert np.allclose(f.sum(1), TOPK)
    assert (f[:, 0] > f[:, 1]).all()


def test_solver_budget_and_monotone(tmp_path):
    rp, _, f_old = _replanner(tmp_path)
    s = rp.solver
    idx, _ = s.solve(f_old)
    assert s.pers[idx].sum() <= s.budget * (1 + 1e-9)
    f2 = f_old.copy(); f2[0, 3] *= 20
    hot1, hot2 = s.hot_rows(idx), s.hot_rows(s.solve(f2)[0])
    assert hot2[0, 3].sum() >= hot1[0, 3].sum()


def test_target_respects_caps_and_base(tmp_path):
    rp, _, f_old = _replanner(tmp_path, gb_frac=0.3)
    tgt = rp.plan_target(rp.prior)[0]
    for (l, p), lst in tgt.items():
        assert len(lst) <= rp.cap[p]
        assert lst == sorted(lst)
        for e, b in lst:
            assert rp.base_tier[p][l, e, b] != 0           # never re-promotes a base-hot block


def test_job_apply_layout_poison_restore(tmp_path):
    rp, tables, f_old = _replanner(tmp_path)
    orig = {l: ({p: t.clone() for p, t in tables[l][0].items()}, {p: t.clone() for p, t in tables[l][1].items()})
            for l in range(L)}
    job = rp.start_job(sync=True, prior_only=True)
    assert job.error is None, job.error
    row = rp.apply_job(job)
    assert row["adds"] > 0
    for l in range(L):
        for p in P:
            a = rp.arenas[l][p]
            ro = a.row_off.numpy()
            assert ro[0] == 0 and (np.diff(ro) % 32 == 0).all() and ro[-1] == 32 * len(a.content)
            ki = a.k_index.to(torch.int32).numpy()
            for i, (e, b) in enumerate(a.content):
                assert ro[e] <= i * 32 < ro[e + 1]
                assert (ki[i * 32:(i + 1) * 32] == np.arange(b * 32, b * 32 + 32)).all()
                c, s = rp.reader.data[(l, e, p, b)]
                assert torch.equal(a.codes[i * tr.CODE_ROWS:(i + 1) * tr.CODE_ROWS], c)
                assert torch.equal(a.scales[i], s[0])
            # poison: exactly the promoted blocks' static rows are NaN, nothing else
            wa, ct = tables[l]
            nan_w = torch.isnan(wa[p]).sum().item(); nan_c = torch.isnan(ct[p]).sum().item()
            nw = sum(32 for e, b in a.content if rp.base_tier[p][l, e, b] == 1)
            nc = sum(32 for e, b in a.content if rp.base_tier[p][l, e, b] == 2)
            assert (nan_w, nan_c) == (nw, nc)
            assert not torch.isnan(ct[p][-8:]).any()         # padding rows untouched
    # second job with skewed routing: diff only, restores what left
    rp.recorder = SimpleNamespace(route=torch.zeros(L, E, dtype=torch.int64),
                                  route_prefill=torch.zeros(L, E, dtype=torch.int64))
    rp.recorder.route[:, 5] = 4000; rp.recorder.route[:, 6] = 4000
    calls0 = rp.reader.calls
    before = {(l, p): set(rp.arenas[l][p].content) for l in range(L) for p in P}
    job2 = rp.start_job(sync=True)
    rp.apply_job(job2)
    for l in range(L):
        for p in P:
            now = set(rp.arenas[l][p].content)
            gone = before[(l, p)] - now
            for e, b in gone:
                tier, rows = rp._static_rows(l, p, e, b)
                t = tables[l][0][p] if tier == 1 else tables[l][1][p]
                o = orig[l][0][p] if tier == 1 else orig[l][1][p]
                assert torch.equal(t[torch.as_tensor(rows)], o[torch.as_tensor(rows)])
            added = now - before[(l, p)]
            assert all((l, e, p, b) in rp.reader.data for e, b in added)
    assert sum(len(v) for v in job2.adds.values()) <= sum(len(v) for v in job2.target.values())
    assert rp.reader.calls > calls0


def test_env_config():
    c = PrismEnvConfig({"SGLANG_PRISM_REPLAN_GB": "3", "SGLANG_PRISM_REPLAN_ASSET": "/a.npz",
                        "SGLANG_PRISM_REPLAN_CKPT": "/ck", "SGLANG_PRISM_REPLAN_TURN": "0"})
    assert c.replan_gb == 3.0 and c.replan_asset == "/a.npz" and c.replan_ckpt == "/ck" and not c.replan_turn
    assert PrismEnvConfig({}).replan_gb == 0.0


def test_warm_origin_blocks_staged_from_warm_store(tmp_path):
    """Blocks whose base tier is warm are copied from the pinned warm store (GPU format), not read from
    the checkpoint; the staged bytes equal the warm store rows of that block."""
    rp, tables, f_old = _replanner(tmp_path)
    g = torch.Generator().manual_seed(3)
    for l in range(L):
        rp._warm_store[l] = {}
        for p in P:
            rows = int(rp.handles[l].warm_index[p][0][-1])
            rp._warm_store[l][p] = (torch.randint(0, 255, (rows // 2, N[p]), generator=g, dtype=torch.uint8),
                                    torch.randint(0, 255, (rows // 32, N[p]), generator=g, dtype=torch.uint8))
            for tier in (1, 2):
                rp._block_rows(l, p, tier)
    job = rp.start_job(sync=True, prior_only=True)
    assert job.error is None, job.error
    assert job.n_from_warm > 0
    for (l, p), lst in job.adds.items():
        wr = rp._block_rows(l, p, 1)
        for e, b, j in lst:
            if rp.base_tier[p][l, e, b] == 1:
                r0 = int(wr[e, b])
                assert torch.equal(job.staged[p][0][j], rp._warm_store[l][p][0][r0 // 2: r0 // 2 + tr.CODE_ROWS])
                assert torch.equal(job.staged[p][1][j], rp._warm_store[l][p][1][r0 // 32: r0 // 32 + 1])
                assert (l, e, p, b) not in rp.reader.data
