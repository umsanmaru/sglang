"""turn_replan x threshold controller -- CPU unit tests (no kernels).

Promoted rows count like hot rows for the controller (thr_ctrl.py, "With the turn re-plan"): in neither
kept nor total.  Checked here on the re-planner's bookkeeping: the counting rules of the kernels (static
tiers count every scanned row in total and never keep a poisoned one; the dense delta tier counts
nothing; the step kernel takes prom_units off total for every routed expert) give, for every expert and
projection, exactly the {kept, total} of the static plan in which the promoted rows are hot -- with warm
skip, the kt expert mask (KT_SKIP=1), KT_SKIP=0 and WARM_SKIP=0.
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
    skip masks and the prom_units table."""
    # a delta budget of 4 blocks per projection and layer: room for two fully promoted experts
    rp, tables, f_old = base._replanner(tmp_path, gb_frac=E / 2, settings=base.settings(**env) if env else None)
    for l in range(L):
        rp._wskip[l] = (torch.zeros(E, dtype=torch.bool), torch.zeros(E, dtype=torch.bool))
        rp._ktmask[l] = torch.zeros(E, dtype=torch.uint8)
        rp._prom_dev[l] = torch.zeros(3, E, dtype=torch.int64)
        for p in P:
            for tier in (1, 2):
                rp._block_rows(l, p, tier)
    return rp, tables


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


def _non_hot(rp, l, p, experts):
    return [(e, b) for e in experts for b in range(K[p] // BLK) if rp.base_tier[p][l, e, b] != 0]


def test_prom_units_follow_promote_move_demote(tmp_path):
    """prom_units = 16 x the promoted blocks each expert's static tiers still scan, after every apply."""
    rp, tables = _controller_replanner(tmp_path)
    job = rp.start_job(sync=True, prior_only=True)
    assert job.error is None, job.error
    rp.apply_job(job)
    assert sum(len(rp.arenas[l][p].content) for l in range(L) for p in P) > 0
    _check_prom_units(rp)
    cur = {(l, p): list(rp.arenas[l][p].content) for l in range(L) for p in P}
    tgt = {k: v[::2] + _non_hot(rp, k[0], k[1], [E - 1])[:2] for k, v in cur.items()}
    tgt = {k: sorted(set(v))[: rp.cap[k[1]]] for k, v in tgt.items()}
    rp.apply_job(_job(rp, tgt))
    _check_prom_units(rp)
    rp.apply_job(_job(rp, {}))
    for l in range(L):
        assert not rp._prom_dev[l].any()


def _check_prom_units(rp):
    for l in range(L):
        sgu, sdn = (m.numpy() for m in rp._wskip[l])
        kmask = rp._ktmask[l].numpy().astype(bool) if rp._kt_decode_skip else np.zeros(E, bool)
        want = np.zeros((3, E), np.int64)
        for pi, p in enumerate(P):
            ws = sgu if p != "down" else sdn
            for e, b in rp.arenas[l][p].content:
                t = rp.base_tier[p][l, e, b]
                if (t == 1 and not ws[e]) or (t == 2 and not kmask[e]):
                    want[pi, e] += 16
        assert np.array_equal(rp._prom_dev[l].numpy(), want), l


def _counts(rp, l, keep, replan: bool):
    """{kept, total} [3, E] of one token routed to every expert, under the kernels' counting rules.
    keep[p]: bool [E, K/2] -- the static masks' decision for each pair (scores and thresholds of the plan).
    replan=False: the reference, the static plan in which the promoted rows are hot (never counted)."""
    out = np.zeros((2, 3, E), np.int64)
    sgu, sdn = (m.numpy() for m in rp._wskip[l])
    kmask = rp._ktmask[l].numpy().astype(bool) if rp._kt_decode_skip else np.zeros(E, bool)
    for pi, p in enumerate(P):
        tier = np.repeat(rp.base_tier[p][l], BLK // 2, axis=1)            # [E, K/2] tier of each pair
        prom = np.zeros_like(tier, dtype=bool)
        for e, b in rp.arenas[l][p].content:
            prom[e, b * 16:(b + 1) * 16] = True
        if not replan:
            tier = np.where(prom, 0, tier)                               # static-hot plan
            prom[:] = False
        wskip = (sgu if p != "down" else sdn) if replan else np.zeros(E, bool)
        kskip = kmask if replan else np.zeros(E, bool)
        for e in range(E):
            for t, skipped in ((1, wskip[e]), (2, kskip[e])):
                rows = tier[e] == t
                if not skipped:                                          # static tier scans all its rows
                    out[1, pi, e] += rows.sum()
                    out[0, pi, e] += (keep[p][e] & rows & ~prom[e]).sum()    # poisoned: never kept
            # the dense delta tier counts nothing (hot)
            if replan:
                out[1, pi, e] -= int(rp._prom_dev[l][pi, e])             # step kernel: promoted units
    return out


def test_counts_with_skips_equal_static_hot(tmp_path):
    """Experts 1 and 2 fully promoted (warm skip + kt expert mask), others partly: per expert and
    projection the counts the controller sees equal those of the static plan with the promoted rows hot."""
    rp, tables = _controller_replanner(tmp_path, KT_SKIP=1)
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
        assert not rp._prom_dev[l][:, 1].any()            # both static tiers skip it: nothing scanned
        assert rp._prom_dev[l][:, 3].any() or rp._prom_dev[l][:, 5].any()    # partly promoted: scanned
        for _ in range(3):
            keep = {p: rng.random((E, K[p] // 2)) < 0.4 for p in P}
            assert np.array_equal(_counts(rp, l, keep, True), _counts(rp, l, keep, False))
    _check_prom_units(rp)
    # promote -> demote: prom_units go back to zero with the masks
    rp.apply_job(_job(rp, {}))
    for l in range(L):
        assert not rp._prom_dev[l].any() and not rp._wskip[l][0].any() and not rp._ktmask[l].any()


def test_prom_units_without_kt_skip_hold_cold_rows(tmp_path):
    """KT_SKIP=0: kt keeps scanning (and counting) a fully promoted expert, so only the cold part of its
    promoted rows is in prom_units (the warm phase is skipped)."""
    rp, tables = _controller_replanner(tmp_path)
    tgt = {(l, p): _non_hot(rp, l, p, [1]) for l in range(L) for p in P}
    rp.apply_job(_job(rp, tgt))
    for l in range(L):
        assert not rp._ktmask[l].any()
        for pi, p in enumerate(P):
            nc = int((rp.base_tier[p][l][1] == 2).sum()) * 16
            assert int(rp._prom_dev[l][pi, 1]) == nc
        keep = {p: np.random.default_rng(l).random((E, K[p] // 2)) < 0.5 for p in P}
        assert np.array_equal(_counts(rp, l, keep, True), _counts(rp, l, keep, False))


def test_warm_skip_off_prom_units_hold_every_promoted_row(tmp_path):
    """SGLANG_PRISM_REPLAN_WARM_SKIP=0: no expert leaves a static tier, so every promoted row is scanned
    and in prom_units."""
    rp, tables = _controller_replanner(tmp_path, WARM_SKIP=0, KT_SKIP=1)
    rp.apply_job(_job(rp, {(l, p): _non_hot(rp, l, p, [1]) for l in range(L) for p in P}))
    for l in range(L):
        assert not rp._wskip[l][0].any()
        for pi, p in enumerate(P):
            assert int(rp._prom_dev[l][pi, 1]) == int((rp.base_tier[p][l][1] != 0).sum()) * 16
        keep = {p: np.random.default_rng(7).random((E, K[p] // 2)) < 0.5 for p in P}
        assert np.array_equal(_counts(rp, l, keep, True), _counts(rp, l, keep, False))
