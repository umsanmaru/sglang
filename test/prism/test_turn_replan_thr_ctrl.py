"""turn_replan x threshold controller -- CPU unit tests (no kernels).

The controller's target is the full-K sparsity of the mask decision, wherever a row is computed
(thr_ctrl.py, "With the turn re-plan").  Checked here on the re-planner's bookkeeping:
  * the masked delta tier's score tables hold, slot by slot, the promoted blocks' original scores
    (warm snapshot, kt pair_dot, poison record), across promote / move / demote;
  * the counting rules of the kernels (static tiers count every scanned row in total and never keep a
    poisoned one; the delta tier adds its kept units; skipped experts come from the skip table) give
    exactly the re-plan-off {kept, total} for every expert and projection, with warm skip and the kt
    expert mask (KT_SKIP=1).
The kernel side (step arithmetic, host floor) is in test_thr_ctrl.py; end to end in
test_turn_replan_thr_ctrl_gpu.py.
"""
from __future__ import annotations

import numpy as np
import torch

import test_turn_replan as base
from sglang.srt.layers.moe.prism import turn_replan as tr

L, E, P, K = base.L, base.E, base.P, base.K
BLK = tr.BLK


def _controller_replanner(tmp_path, **env):
    """The CPU re-planner of test_turn_replan plus what register_layer sets up for a controller layer:
    pair_dot tables, warm snapshots, delta score tables, skip masks and the skip-units table."""
    # a delta budget of 4 blocks per projection and layer: room for two fully promoted experts
    rp, tables, f_old = base._replanner(tmp_path, gb_frac=E / 2, settings=base.settings(**env) if env else None)
    g = torch.Generator().manual_seed(11)
    for l in range(L):
        wa, ct = tables[l]
        h = rp.handles[l]
        h.warm_spec_c = {p: torch.randn(wa[p].numel() // 2, generator=g) * 0.1 for p in P}
        h.cold_pair_dot = {p: torch.randn(ct[p].numel() // 2, generator=g) * 0.1 for p in P}
        for p in P:
            rp._warm_orig[(l, p)] = wa[p].numpy().copy()
            rp._warm_c_orig[(l, p)] = h.warm_spec_c[p].numpy().copy()
        rp._dscore[l] = {p: (torch.zeros(rp.cap[p] * BLK), torch.zeros(rp.cap[p] * BLK // 2)) for p in P}
        rp._wskip[l] = (torch.zeros(E, dtype=torch.bool), torch.zeros(E, dtype=torch.bool))
        rp._ktmask[l] = torch.zeros(E, dtype=torch.uint8)
        rp._skip_dev[l] = torch.zeros(3, E, dtype=torch.int64)
        for p in P:
            for tier in (1, 2):
                rp._block_rows(l, p, tier)
    orig = {l: ({p: t.clone() for p, t in tables[l][0].items()}, {p: t.clone() for p, t in tables[l][1].items()})
            for l in range(L)}
    return rp, tables, orig


def _job(rp, target):
    """A job moving every (l, p) to target[(l, p)] (missing keys: empty), staged with zero bytes."""
    job = tr.Job(seq=rp._seq + 1, t_start=0.0)
    rp._seq += 1
    for p in P:
        n = 0
        for l in range(L):
            tgt = sorted(target.get((l, p), []))
            old = set(rp.arenas[l][p].content)
            job.target[(l, p)] = tgt
            job.removes[(l, p)] = sorted(old - set(tgt))
            adds = sorted(set(tgt) - old)
            job.adds[(l, p)] = [(e, b, n + j) for j, (e, b) in enumerate(adds)]
            n += len(adds)
        job.staged[p] = (torch.zeros(max(n, 1), tr.CODE_ROWS, base.N[p], dtype=torch.uint8),
                         torch.zeros(max(n, 1), 1, base.N[p], dtype=torch.uint8))
    return job


def _check_delta_scores(rp, orig):
    """Slot i of the delta tier holds block content[i]'s original a (32 rows) and c (16 pairs)."""
    for l in range(L):
        for p in P:
            a_t, c_t = rp._dscore[l][p]
            for i, (e, b) in enumerate(rp.arenas[l][p].content):
                tier = int(rp.base_tier[p][l, e, b])
                start = int(rp._block_rows(l, p, tier)[e, b])
                a_src = orig[l][0][p] if tier == 1 else orig[l][1][p]
                c_src = rp.handles[l].warm_spec_c[p] if tier == 1 else rp.handles[l].cold_pair_dot[p]
                assert torch.equal(a_t[i * BLK:(i + 1) * BLK], a_src[start:start + BLK]), (l, p, e, b)
                assert torch.equal(c_t[i * 16:(i + 1) * 16], c_src[start // 2:start // 2 + 16]), (l, p, e, b)
                assert not torch.isnan(a_t[i * BLK:(i + 1) * BLK]).any()


def _non_hot(rp, l, p, experts):
    return [(e, b) for e in experts for b in range(K[p] // BLK) if rp.base_tier[p][l, e, b] != 0]


def test_delta_scores_follow_content_through_promote_move_demote(tmp_path):
    rp, tables, orig = _controller_replanner(tmp_path)
    # promote: the planner's own prior-only fill (warm and cold blocks of many experts)
    job = rp.start_job(sync=True, prior_only=True)
    assert job.error is None, job.error
    rp.apply_job(job)
    assert sum(len(rp.arenas[l][p].content) for l in range(L) for p in P) > 0
    _check_delta_scores(rp, orig)
    # move: a different set (some blocks stay, some leave, new ones arrive, slots compact)
    cur = {(l, p): list(rp.arenas[l][p].content) for l in range(L) for p in P}
    tgt = {k: v[::2] + _non_hot(rp, k[0], k[1], [E - 1])[:2] for k, v in cur.items()}
    tgt = {k: sorted(set(v))[: rp.cap[k[1]]] for k, v in tgt.items()}
    rp.apply_job(_job(rp, tgt))
    _check_delta_scores(rp, orig)
    # the static tables are poisoned exactly at the promoted rows (unchanged mechanism)
    for l in range(L):
        for p in P:
            nw = sum(BLK for e, b in rp.arenas[l][p].content if rp.base_tier[p][l, e, b] == 1)
            assert int(torch.isnan(tables[l][0][p]).sum()) == nw
    # demote everything: static tables restored bit for bit, nothing left in the delta tier
    rp.apply_job(_job(rp, {}))
    for l in range(L):
        for p in P:
            assert rp.arenas[l][p].content == []
            assert torch.equal(tables[l][0][p], orig[l][0][p]) and torch.equal(tables[l][1][p], orig[l][1][p])
            assert not rp._skip_dev[l].any()


def _counts(rp, l, keep, replan: bool):
    """{kept, total} [3, E] of one token routed to every expert, under the kernels' counting rules.
    keep[p]: bool [E, K/2] -- the mask decision of each pair (the same with and without re-plan: the
    delta tier masks with the same tables and original scores)."""
    out = np.zeros((2, 3, E), np.int64)
    sgu, sdn = (m.numpy() for m in rp._wskip[l])
    kmask = rp._ktmask[l].numpy().astype(bool)
    for pi, p in enumerate(P):
        tier = np.repeat(rp.base_tier[p][l], BLK // 2, axis=1)            # [E, K/2] tier of each pair
        prom = np.zeros_like(tier, dtype=bool)
        if replan:
            for e, b in rp.arenas[l][p].content:
                prom[e, b * 16:(b + 1) * 16] = True
        wskip = (sgu if p != "down" else sdn) if replan else np.zeros(E, bool)
        kskip = kmask if replan else np.zeros(E, bool)
        for e in range(E):
            for t, skipped in ((1, wskip[e]), (2, kskip[e])):
                rows = tier[e] == t
                if not skipped:                                          # static tier scans all its rows
                    out[1, pi, e] += rows.sum()
                    out[0, pi, e] += (keep[p][e] & rows & ~prom[e]).sum()    # poisoned: never kept
            out[0, pi, e] += (keep[p][e] & prom[e]).sum()                # delta tier: kept units
            if replan:
                out[1, pi, e] += int(rp._skip_dev[l][pi, e])             # step kernel: skip units
    return out


def test_counts_with_skips_equal_replan_off(tmp_path):
    """Experts 1 and 2 fully promoted (warm skip + kt expert mask), others partly: per expert and
    projection the counts the controller sees equal the re-plan-off counts."""
    rp, tables, orig = _controller_replanner(tmp_path, KT_SKIP=1)
    tgt = {}
    for l in range(L):
        for p in P:
            full = _non_hot(rp, l, p, [1, 2])
            part = [eb for eb in _non_hot(rp, l, p, [3, 5]) if eb[1] % 2 == 0]     # cold only
            tgt[(l, p)] = sorted(set(full + part))[: rp.cap[p]]
            assert set(full) <= set(tgt[(l, p)]), "cap too small for the test"
    rp.apply_job(_job(rp, tgt))
    rng = np.random.default_rng(0)
    for l in range(L):
        sgu, sdn = rp._wskip[l]
        assert sgu[1] and sgu[2] and sdn[1] and sdn[2] and not sgu[3]
        assert rp._ktmask[l][1] and rp._ktmask[l][2] and not rp._ktmask[l][3]
        assert rp._skip_dev[l][:, 1].all() and not rp._skip_dev[l][:, 3].any()
        for _ in range(3):
            keep = {p: rng.random((E, K[p] // 2)) < 0.4 for p in P}
            assert np.array_equal(_counts(rp, l, keep, True), _counts(rp, l, keep, False))
    # promote -> demote: the skip table goes back to zero with the masks
    rp.apply_job(_job(rp, {}))
    for l in range(L):
        assert not rp._skip_dev[l].any() and not rp._wskip[l][0].any() and not rp._ktmask[l].any()


def test_skip_units_without_kt_skip_count_warm_only(tmp_path):
    """KT_SKIP=0: kt keeps scanning (and counting) a fully promoted expert, so only the warm part of
    its promoted rows is in the skip table."""
    rp, tables, orig = _controller_replanner(tmp_path)
    tgt = {(l, p): _non_hot(rp, l, p, [1]) for l in range(L) for p in P}
    rp.apply_job(_job(rp, tgt))
    for l in range(L):
        assert not rp._ktmask[l].any()
        for pi, p in enumerate(P):
            nw = int((rp.base_tier[p][l][1] == 1).sum()) * 16
            assert int(rp._skip_dev[l][pi, 1]) == nw
        keep = {p: np.random.default_rng(l).random((E, K[p] // 2)) < 0.5 for p in P}
        assert np.array_equal(_counts(rp, l, keep, True), _counts(rp, l, keep, False))


def test_warm_skip_off_leaves_skip_units_zero(tmp_path):
    """SGLANG_PRISM_REPLAN_WARM_SKIP=0: no expert leaves a static tier, nothing to add."""
    rp, tables, orig = _controller_replanner(tmp_path, WARM_SKIP=0, KT_SKIP=1)
    rp.apply_job(_job(rp, {(l, p): _non_hot(rp, l, p, [1]) for l in range(L) for p in P}))
    for l in range(L):
        assert not rp._skip_dev[l].any() and not rp._wskip[l][0].any()
        keep = {p: np.random.default_rng(7).random((E, K[p] // 2)) < 0.5 for p in P}
        assert np.array_equal(_counts(rp, l, keep, True), _counts(rp, l, keep, False))
