"""Reset to the just-loaded state (PrismRuntime.reset_state) -- GPU parity (mxfp4 store, kt cold, k2wl2).

Two executors with the same plan and weights, each with a turn re-plan (and, parametrized, a threshold
controller) and a routing recorder; both get the same "load-time fill" (an explicit job, then
mark_load_state).  Executor A then decodes through migrations (and controller windows) and is reset; B is
fresh.  After the reset:
  * the re-planner state A's decode path reads equals B's bit for bit: arena bytes, row_off / k_index,
    content, poison records, warm (device) and kt (host) score tables, warm skip vectors, kt expert mask,
    the controller's promoted-units table; the controller state (alpha, live device / host tables incl. the kt floor,
    counters, window position, log) and the routing counters equal B's;
  * the same input sequence (prefill, decode steps, a migration, several controller windows) gives
    bit-identical outputs, counters, alpha and windows on A and B.
Sync and async apply, controller on and off; reset with a job in flight (default apply stopped between
layers; async build not switched; switched + next built); a second reset moves nothing.  Cold source
(SGLANG_PRISM_REPLAN_COLD_SOURCE) slab and file: the restore job reads its cold blocks from kt's cold slab or
the checkpoint reader, and the result equals the fresh executor either way.
KT_SKIP=1 is in test_turn_replan_reset_skip_gpu.py (own process, like test_turn_replan_skip_gpu.py).
"""
import json
from types import SimpleNamespace

import pytest
import torch

import test_turn_replan_gpu as g
import test_turn_replan_thr_ctrl_gpu as tc
from test_turn_replan_gpu import BASE, PROMOTE, _inputs, _make_job, _weights, cuda_required, kt_required

LAYERS = (0, 1)
P = ("gate", "up", "down")


# ── fixtures ───────────────────────────────────────────────────────────────
def _setup(tmp_path, w, calib, cpath, ctrl_on, fill=PROMOTE, fill_experts=range(g.E)):
    from sglang.srt.layers.moe.prism.route_stats import RouteRecorder

    if ctrl_on:
        plan = tc._plan(BASE, cpath, len(LAYERS))
        ex, ctrl = tc._executor(plan, calib, w, layers=LAYERS)
        rp = tc._replanner(tmp_path, ex, ctrl, w, layers=LAYERS)
    else:
        plan = g._plan(BASE, cpath, len(LAYERS))
        ex, ctrl = g._executor(plan, calib, w, layers=LAYERS), None
        rp = g._replanner(tmp_path, ex, w, layers=LAYERS)
    rec = RouteRecorder(len(LAYERS), g.E, g.TOPK, "cuda", None, max_rows=g.MAX_TOKENS * g.TOPK)
    for l in LAYERS:
        rec.register_layer(l)
    ex._route_stats = rec
    rp.recorder = rec
    rp.turn_enabled = False                 # jobs are explicit here (the solver asset is a stub)
    rp.apply_job(_make_job(rp, fill, LAYERS, fill_experts))   # the load-time fill uses the default apply
    rp.mark_load_state()                    # what the load-time fill does at its end
    rt = SimpleNamespace(_executor=ex, _replan=rp, thr_ctrl=ctrl)
    from sglang.srt.layers.moe.prism.runtime.context import PrismRuntime

    rt.replan_status = lambda: PrismRuntime.replan_status(rt)
    rt.reset_state = lambda: PrismRuntime.reset_state(rt)
    return SimpleNamespace(ex=ex, ctrl=ctrl, rp=rp, rec=rec, rt=rt)


def _teq(x, y):
    x, y = x.detach().cpu(), y.detach().cpu()
    if x.dtype != y.dtype or x.shape != y.shape:
        return False
    if x.is_floating_point():
        return torch.equal(torch.isnan(x), torch.isnan(y)) and torch.equal(torch.nan_to_num(x), torch.nan_to_num(y))
    return torch.equal(x, y)


def _rp_state(rp):
    """Everything the decode / prefill path reads from the re-planner (plus its bookkeeping)."""
    out = {}
    for l in LAYERS:
        for p in P:
            a = rp.arenas[l][p]
            out[("arena", l, p)] = [a.codes, a.scales, a.row_off, a.k_index]
            out[("content", l, p)] = list(a.content)
            h = rp.handles[l]
            out[("tables", l, p)] = [t for t in (h.warm_spec_a[p], h.cold_table[p]) if t is not None]
        out[("wskip", l)] = list(rp._wskip[l])
        out[("ktmask", l)] = [] if rp._ktmask.get(l) is None else [rp._ktmask[l]]
        out[("prom_dev", l)] = [] if rp._prom_dev.get(l) is None else [rp._prom_dev[l]]
        out[("pv", l)] = [t for d in (rp._pv_keep, rp._pv_s) for t in ([d[l]] if l in d else [])]
    out["poison"] = {k: (v[0], v[1].tobytes()) for k, v in rp._poisoned.items()}
    out["book"] = (rp._seq, rp._last_prefill is None, rp._min_tokens_now, rp._last_job_dtok, rp._tok_ema,
                   rp._last_job_start_tok, rp.n_deferred, rp._job, getattr(rp, "_turn_pending", False),
                   rp._stage_free is None, rp._last_flip_ev is None)
    return out


def _ctrl_state(ctrl):
    if ctrl is None:
        return {}
    return {(l, k): v for l in LAYERS for k, v in vars(ctrl.layer(l)).items() if isinstance(v, torch.Tensor)}


def _assert_same(a, b):
    sa, sb = _rp_state(a.rp), _rp_state(b.rp)
    assert sa.keys() == sb.keys()
    for k in sa:
        if isinstance(sa[k], list) and sa[k] and isinstance(sa[k][0], torch.Tensor):
            assert len(sa[k]) == len(sb[k]) and all(_teq(x, y) for x, y in zip(sa[k], sb[k])), k
        else:
            assert sa[k] == sb[k], (k, sa[k], sb[k])
    ca, cb = _ctrl_state(a.ctrl), _ctrl_state(b.ctrl)
    assert ca.keys() == cb.keys()
    for k in ca:
        assert _teq(ca[k], cb[k]), k
    assert _teq(a.rec.route, b.rec.route) and _teq(a.rec.route_prefill, b.rec.route_prefill)


def _sequence(s, seed, schedule, steps):
    """A prefill (both layers), then `steps` decode steps; schedule {step: blocks} migrates before that step
    (async: the job's boundaries interleave with the following steps).  Returns every output."""
    outs = []
    x, ids, wt = _inputs(8, seed)
    for l in LAYERS:
        outs.append(s.ex.run_layer(l, x, ids, wt, swiglu_limit=10.0))
    job = None
    for t in range(steps):
        if t in schedule:
            assert job is None
            job = _make_job(s.rp, schedule[t], LAYERS)
        if job is not None:
            row = s.rp.apply_step_async(job) if s.rp.opts.async_apply else s.rp.apply_job(job)
            if row is not None:
                job = None
        x, ids, wt = _inputs(1, seed + 1 + t)
        for l in LAYERS:
            outs.append(s.ex.run_layer(l, x, ids, wt, swiglu_limit=10.0))
    assert job is None
    torch.cuda.synchronize()
    return outs


def _report(ctrl):
    return None if ctrl is None else json.dumps(ctrl.report(), sort_keys=True)


def _pair(tmp_path, monkeypatch, ctrl_on, async_apply, **kw):
    if async_apply:
        monkeypatch.setenv("SGLANG_PRISM_REPLAN_ASYNC_APPLY", "1")
    w = _weights()
    calib, cpath = g._calib(tmp_path, tc.THR_MID, n_layers=len(LAYERS))
    a = _setup(tmp_path, w, calib, cpath, ctrl_on, **kw)
    b = _setup(tmp_path, w, calib, cpath, ctrl_on, **kw)
    assert a.rp.opts.async_apply == async_apply
    return a, b


def _check_same_future(a, b, seed=5000):
    """The same input sequence on A (reset) and B (fresh): bit-identical outputs, counters, windows."""
    sched = {3: (4,), 9: (2, 4, 6)}
    oa = _sequence(a, seed, sched, 3 * tc.W + 2)
    ob = _sequence(b, seed, sched, 3 * tc.W + 2)
    for i, (x, y) in enumerate(zip(oa, ob)):
        assert torch.equal(x, y), f"output {i} differs after reset"
    _assert_same(a, b)
    assert _report(a.ctrl) == _report(b.ctrl)
    if a.ctrl is not None:
        assert a.ctrl.report()[0]["windows_done"] == 3


# ── tests ──────────────────────────────────────────────────────────────────
@cuda_required
@kt_required
@pytest.mark.parametrize("async_apply", [False, True])
@pytest.mark.parametrize("ctrl_on", [False, True])
def test_reset_equals_fresh_executor(tmp_path, monkeypatch, ctrl_on, async_apply):
    a, b = _pair(tmp_path, monkeypatch, ctrl_on, async_apply)
    _assert_same(a, b)                                   # sanity: two fresh executors agree
    _sequence(a, 100, {2: (4,), 7: (2, 4, 6), 12: (6,)}, 4 * tc.W + 1)
    if ctrl_on:
        assert a.ctrl.report()[0]["windows_done"] == 4
        assert not torch.equal(a.ctrl.layer(0).alpha, b.ctrl.layer(0).alpha)
    assert a.rp.arenas[0]["gate"].content != b.rp.arenas[0]["gate"].content
    out = a.rt.reset_state()
    assert out["replan"]["adds"] > 0 and out["replan"]["removes"] > 0
    assert out["replan_status"]["resets"] == 1
    if ctrl_on:
        assert out["thr_ctrl"]["windows_cleared"] == 4
    _assert_same(a, b)
    _check_same_future(a, b)
    again = a.rt.reset_state()                           # after the future run: back again
    assert again["replan"]["adds"] + again["replan"]["removes"] > 0
    b.rt.reset_state()
    _assert_same(a, b)
    third = a.rt.reset_state()
    assert (third["replan"]["adds"], third["replan"]["removes"], third["replan"]["h2d_bytes"]) == (0, 0, 0)
    _assert_same(a, b)


@cuda_required
@kt_required
@pytest.mark.parametrize("ctrl_on", [False, True])
@pytest.mark.parametrize("cold_source", ["slab", "file"])
def test_reset_restore_reads_the_cold_source(tmp_path, monkeypatch, cold_source, ctrl_on):
    """The restore job stages the cold-tier blocks it brings back from the selected cold source; reset with
    either source equals the fresh executor (state now, and the same future)."""
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_COLD_SOURCE", cold_source)
    a, b = _pair(tmp_path, monkeypatch, ctrl_on, False)
    assert a.rp.cold_source == cold_source == b.rp.cold_source, a.rp.cold_source_reason
    _assert_same(a, b)
    _sequence(a, 400, {2: (6,), 6: (3, 7)}, 2 * tc.W + 1)   # content ends at (3, 7): the fill's 2, 4 are gone
    a.rp.log_path = str(tmp_path / "replan_a.jsonl")
    out = a.rt.reset_state()
    r = out["replan"]
    n_cold = len(LAYERS) * g.E * len(P)                  # block 4 of every expert, layer and projection
    assert r["cold_source"] == cold_source and out["replan_status"]["cold_source"] == cold_source
    assert r["adds"] == 2 * n_cold and r["removes"] == 2 * n_cold
    assert r["from_cold_slab"] == (n_cold if cold_source == "slab" else 0)
    assert 0 < r["cold_bytes"] < r["h2d_bytes"]          # block 2 is warm: from the warm store / reader
    with open(a.rp.log_path) as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    assert rows[-1]["kind"] == "reset" and rows[-1]["from_cold_slab"] == r["from_cold_slab"]
    _assert_same(a, b)
    _check_same_future(a, b, seed=8000)


@cuda_required
@kt_required
@pytest.mark.parametrize("ctrl_on", [False, True])
def test_reset_after_partial_default_apply(tmp_path, monkeypatch, ctrl_on):
    a, b = _pair(tmp_path, monkeypatch, ctrl_on, False)
    _sequence(a, 200, {}, 3)
    job = _make_job(a.rp, (4,), LAYERS)
    job.done.set()
    a.rp._job = job
    assert a.rp.apply_job(job, layers=[0]) is None       # layer 0 switched, layer 1 not yet
    out = a.rt.reset_state()
    assert out["replan"]["dropped_job"]["state"] == "partially_applied"
    _assert_same(a, b)
    _check_same_future(a, b, seed=6000)


@cuda_required
@kt_required
@pytest.mark.parametrize("boundaries", [1, 2])
@pytest.mark.parametrize("ctrl_on", [False, True])
def test_reset_during_async_apply(tmp_path, monkeypatch, ctrl_on, boundaries):
    """boundaries=1: layer 0 built on the side stream, not switched; 2: layer 0 switched, layer 1 built."""
    a, b = _pair(tmp_path, monkeypatch, ctrl_on, True)
    _sequence(a, 300, {}, 2)
    job = _make_job(a.rp, (4,), LAYERS)
    job.done.set()
    a.rp._job = job
    for _ in range(boundaries):
        assert a.rp.apply_step_async(job) is None
    assert job.built is not None                         # a build in flight (not synchronized)
    out = a.rt.reset_state()
    assert out["replan"]["dropped_job"]["state"] == "built"
    _assert_same(a, b)
    _check_same_future(a, b, seed=7000)
