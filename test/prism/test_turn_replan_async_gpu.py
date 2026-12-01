"""turn_replan side-stream apply (SGLANG_PRISM_REPLAN_ASYNC_APPLY=1) -- GPU parity.  Written for phase B,
not run yet (GPU 0 was busy).  Same fixtures as test_turn_replan_gpu.py (mxfp4 store, kt cold, k2wl2).

What must hold with the side-stream apply:
  * during an apply (a build in flight on the side stream, flip not yet enqueued) every layer still equals
    the static plan of its OLD placement; right after its flip, the static plan of its NEW placement --
    checked at every step, without a host sync between the apply call and the decode call;
  * a captured CUDA graph replayed across async applies matches the static plans (buffers in place);
  * promoted rows are computed once at thresholds 0 / mid / inf, also with all-zero score tables;
  * prefill stays bit-identical to the base plan, also while a build is in flight;
  * demoting everything restores the static score tables bit for bit (host snapshot of the warm tables,
    kt tables from the poison record) and the output equals the base plan.
"""
import pytest
import torch

import test_turn_replan_gpu as g
from test_turn_replan_gpu import (BASE, PROMOTE, _bands_promoted, _calib, _close, _executor, _inputs, _make_job,
                                  _plan, _replanner, _weights, cuda_required, kt_required)

OLD_B = [[0, 96, "hot"], [96, 128, "warm"], [128, 512, "cold"]]                      # block 2 promoted
NEW_B = [[0, 64, "hot"], [64, 128, "warm"], [128, 160, "hot"], [160, 512, "cold"]]   # block 4 promoted


@pytest.fixture(autouse=True)
def _async_env(monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_ASYNC_APPLY", "1")


def _run_async(rp, job, between=None):
    """Drive one job through the side-stream apply, one step boundary at a time; `between(step)` runs the
    'decode step' right after each boundary (no host sync in between)."""
    step = 0
    while True:
        row = rp.apply_step_async(job)
        if between is not None:
            between(step)
        step += 1
        if row is not None:
            return row, step
        assert step < 100


def _migrate_async(rp, blocks, layers=(0,), experts=range(g.E)):
    return _run_async(rp, _make_job(rp, blocks, layers, experts))


@cuda_required
@kt_required
def test_async_apply_parity_every_step(tmp_path):
    w = _weights(seed=8)
    calib, cpath = _calib(tmp_path, 0.05, n_layers=2)
    ex = _executor(_plan(BASE, cpath, 2), calib, w, layers=(0, 1))
    rp = _replanner(tmp_path, ex, w, layers=(0, 1))
    assert rp.opts.async_apply and rp._side is not None
    ref_old = _executor(_plan(OLD_B, cpath, 2), calib, w, layers=(0, 1))
    ref_new = _executor(_plan(NEW_B, cpath, 2), calib, w, layers=(0, 1))
    _migrate_async(rp, (2,), layers=(0, 1))
    job = _make_job(rp, (4,), layers=(0, 1))
    new_tgt = {l: job.target[(l, "gate")] for l in (0, 1)}
    seen = set()

    def decode(step):
        for s in range(2):
            x, ids, wt = _inputs(1, 600 + 10 * step + s)
            for l in (0, 1):
                state = rp.arenas[l]["gate"].content == new_tgt[l]   # host view: flipped or not
                seen.add((l, state))
                a = ex.run_layer(l, x, ids, wt, swiglu_limit=10.0)
                b = (ref_new if state else ref_old).run_layer(l, x, ids, wt, swiglu_limit=10.0)
                torch.cuda.synchronize()
                _close(a, b)

    decode(-1)
    row, steps = _run_async(rp, job, between=decode)
    assert steps == 3                                       # build L0 | flip L0 + build L1 | flip L1
    assert seen == {(0, False), (0, True), (1, False), (1, True)}
    assert row["mode"] == "async" and row["adds"] > 0 and row["max_step_stall_s"] < 1.0


@cuda_required
@kt_required
def test_async_apply_under_cuda_graph_replay(tmp_path):
    w = _weights(seed=4)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    _migrate_async(rp, (2,))
    x0, ids0, w0 = _inputs(1, 9)
    sx, sids, sw = x0.clone(), ids0.clone(), w0.clone()
    ex._force_graph_path = True
    for _ in range(2):
        ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
    ref_old = _executor(_plan(OLD_B, cpath), calib, w)
    ref_new = _executor(_plan(NEW_B, cpath), calib, w)
    job = _make_job(rp, (4,))
    new_tgt = job.target[(0, "gate")]

    def replay(step):
        state = rp.arenas[0]["gate"].content == new_tgt
        for s in range(2):
            x, ids, wt = _inputs(1, 700 + 10 * step + s)
            sx.copy_(x); sids.copy_(ids); sw.copy_(wt)
            graph.replay()
            torch.cuda.synchronize()
            _close(out.clone(), (ref_new if state else ref_old).run_layer(0, x, ids, wt, swiglu_limit=10.0))

    replay(-1)
    _run_async(rp, job, between=replay)
    replay(99)


@cuda_required
@kt_required
@pytest.mark.parametrize("thr,zero", [(0.0, False), (0.05, False), (1e9, False), (0.0, True)])
def test_async_promoted_rows_once(tmp_path, thr, zero):
    w = _weights()
    calib, cpath = _calib(tmp_path, thr, zero=zero)
    ex = _executor(_plan(BASE, cpath), calib, w)
    ref = _executor(_plan(_bands_promoted(), cpath), calib, w)
    base = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    _migrate_async(rp, PROMOTE)
    torch.cuda.synchronize()
    h = rp.handles[0]
    n_nan = sum(int(torch.isnan(t).sum()) for t in list(h.warm_spec_a.values()) + list(h.cold_table.values())
                if t is not None)
    assert n_nan == 3 * g.E * 2 * 32
    for s in range(6):
        x, ids, wt = _inputs(1, 800 + s)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = ref.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        _close(a, b)
    for m in (3, 40):
        x, ids, wt = _inputs(m, 900 + m)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        c = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert torch.equal(a, c), "prefill must not see the re-plan"


@cuda_required
@kt_required
def test_async_prefill_bit_identical_with_build_in_flight(tmp_path):
    w = _weights(seed=3)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor(_plan(BASE, cpath), calib, w)
    base = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    _migrate_async(rp, (2,))

    def prefill(step):
        x, ids, wt = _inputs(40, 950 + step)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)       # no sync: the side-stream build may run
        c = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert torch.equal(a, c)

    _run_async(rp, _make_job(rp, (4,)), between=prefill)


@cuda_required
@kt_required
def test_async_demotion_restores_tables_and_base_output(tmp_path):
    w = _weights(seed=5)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor(_plan(BASE, cpath), calib, w)
    base = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    h = rp.handles[0]
    snap = {(k, p): t.clone() for k, d in (("w", h.warm_spec_a), ("c", h.cold_table)) for p, t in d.items()
            if t is not None}
    _migrate_async(rp, PROMOTE)
    _migrate_async(rp, ())                                   # everything leaves the delta tier
    torch.cuda.synchronize()
    for (k, p), t0 in snap.items():
        t = (h.warm_spec_a if k == "w" else h.cold_table)[p]
        assert torch.equal(t, t0), f"{k} {p} table not restored"
    assert not rp._poisoned
    for s in range(4):
        x, ids, wt = _inputs(1, 990 + s)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert _close(a, b, tol=1e-3) < 1e-3


@cuda_required
@kt_required
def test_async_matches_sync_apply_bytes(tmp_path, monkeypatch):
    """Same job through the sync and the async apply: identical arenas, row_off, k_index, tables."""
    w = _weights(seed=6)
    calib, cpath = _calib(tmp_path, 0.05)
    exa = _executor(_plan(BASE, cpath), calib, w)
    rpa = _replanner(tmp_path, exa, w)
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_ASYNC_APPLY", "0")
    exs = _executor(_plan(BASE, cpath), calib, w)
    (tmp_path / "s").mkdir()
    rps = _replanner(tmp_path / "s", exs, w)
    assert not rps.opts.async_apply
    for blocks in ((2,), (4, 6), ()):
        _migrate_async(rpa, blocks)
        rps.apply_job(_make_job(rps, blocks))
        torch.cuda.synchronize()
        for p in ("gate", "up", "down"):
            a, s = rpa.arenas[0][p], rps.arenas[0][p]
            n = len(a.content)
            assert a.content == s.content
            assert torch.equal(a.codes[: n * 16], s.codes[: n * 16]) and torch.equal(a.scales[:n], s.scales[:n])
            assert torch.equal(a.row_off, s.row_off) and torch.equal(a.k_index[: n * 32], s.k_index[: n * 32])
        for d in ("warm_spec_a", "cold_table"):
            for p, t in getattr(rpa.handles[0], d).items():
                if t is not None:
                    assert torch.equal(torch.nan_to_num(t, nan=-1.0),
                                       torch.nan_to_num(getattr(rps.handles[0], d)[p], nan=-1.0))
