"""turn_replan x online threshold controller -- GPU parity (mxfp4 store, kt_tile_k2_mxfp4 cold, k2wl2).

Two executors with the same plan, weights and controller settings (small window, so a run crosses
several windows): one with the turn re-plan moving blocks between tiers, one without.  For the same
decode inputs, at every step:
  * the {kept, total} counts the controller sees are equal (gate/up exactly; down up to the bf16
    rounding of its input, which goes through a different partial split -- see _check_counts);
  * alpha and the realized sparsity of every finished window are equal (same rule);
  * the outputs are equal up to the bf16 partial split (the same tolerance as test_turn_replan_gpu.py);
    with nothing promoted the outputs are bit-identical;
  * kt's thresholds stay >= THR_FLOOR through every controller rewrite (a zero threshold would make kt
    keep the NaN-poisoned pairs: rows computed twice -- negative control included).
Covers sync and async apply, promote -> move -> demote, a CUDA graph replayed across migrations, fully
promoted experts (warm skip), hash layers (all-zero score tables, zero thresholds) and mask_stats.
KT_SKIP=1 is in test_turn_replan_thr_ctrl_skip_gpu.py (own process, like test_turn_replan_skip_gpu.py).
"""
import copy

import pytest
import torch

import test_turn_replan_gpu as g
from test_turn_replan_gpu import (BASE, PROMOTE, _calib, _close, _inputs, _make_job, _weights,
                                  cuda_required, kt_required)

W = 4                     # controller window (decode steps)
MU = 1.0                  # alpha moves visibly every window without saturating (see THR_MID)
# Calibrated threshold of the parity runs: with the test inputs (x ~ N(0, 1/16), wn in [0.5, 1.5]) it masks
# roughly 40% of the warm/cold pairs, so the realized sparsity is near the budget P and alpha stays in range.
THR_MID = 0.3


def _plan(bands, calib_path, n_layers=1, overrides=None):
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static

    nn = numa_node_count()
    shards = [[0, 0, 256], [1, 256, 512]] if nn >= 2 else [[0, 0, 512]]
    ent = {"bands": bands, "cold_shards": shards, "p": g.P, "lambda": g.LAM}
    raw = {"schema_version": 2, "model_id": "test/tiny-mxfp4-replan-ctrl",
           "dims": dict(g.DIMS, num_layers=n_layers),
           "kernels": {"gpu_warm": "gemv_worklist_mxfp4", "cpu_cold": "kt_tile_k2_mxfp4"},
           "default": {"gate": dict(ent), "up": dict(ent), "down": dict(ent)},
           "sparsity": {"score": "k2wl2", "calib": {"path": calib_path, "sha256": "a" * 64},
                        "pmax": g.PMAX, "grid": g.GRID, "ng": g.NG, "renorm_it": g.RENORM,
                        "controller": {"window": W, "mu": MU, "alpha_min": 0.25, "alpha_max": 4.0}}}
    if overrides:
        raw["overrides"] = overrides
    plan = parse_plan(raw)
    validate_static(plan)
    return plan


def _executor(plan, calib, w, layers=(0,), mask_stats_path=None):
    """Executor with a threshold controller, wired as method.py does: kt reads the controller's live host
    tables and adds to its pinned counter; the GPU tiers read the live device tables."""
    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
    from sglang.srt.layers.moe.prism.executor import PrismExecutor
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.resources import ExecutionResources, ResourceSpec
    from sglang.srt.layers.moe.prism.thr_ctrl import ThresholdController
    from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

    calib = copy.deepcopy(calib)
    ctrl = ThresholdController(plan)
    cold = KtColdBackend(plan, max_tokens=g.MAX_TOKENS, num_numa_nodes=numa_node_count(), cpuinfer_threads=4)
    cold.keep_replan_index = True
    spec = ResourceSpec.from_plan(plan, max_tokens=g.MAX_TOKENS, device=torch.device("cuda"))
    stats = None
    if mask_stats_path is not None:
        from sglang.srt.layers.moe.prism.mask_stats import MaskStats
        stats = MaskStats(plan, calib, str(mask_stats_path), every=4, thr_ctrl=ctrl)
    ex = PrismExecutor(plan, ExecutionResources(spec), cold, thr_ctrl=ctrl, mask_stats=stats)
    for l in layers:
        prepared = prepare_layer_weights(l, plan=plan, calib=calib, device=torch.device("cuda"), **w)
        st = ctrl.register_layer(l, prepared.thr, torch.device("cuda"))
        prepared.thr = st.host_tables()
        cold.load_layer(l, prepared.cold, prepared.thr, keep_counter=st.cpu_ctr)
        ex.register_layer(l, prepared)
    return ex, ctrl


def _replanner(tmp_path, ex, ctrl, w, layers=(0,)):
    from sglang.srt.layers.moe.prism.formats import MXFP4
    from sglang.srt.layers.moe.prism.runtime.config import PrismEnvConfig
    from sglang.srt.layers.moe.prism.turn_replan import TurnReplanner

    nl = len(layers)
    rp = TurnReplanner(g._asset(tmp_path, nl), None, "cuda", budget_bytes=nl * 64 * 3 * (16 * 512 + 512),
                       num_layers=nl, num_experts=g.E, top_k=g.TOPK, hidden=g.H, inter=g.I, fmt=MXFP4,
                       settings=PrismEnvConfig().replan_settings())
    rp.reader = g._Reader(w)
    for l in layers:
        rp.register_layer(l, ex._tiers[l], ex._cold, thr_state=ctrl.layer(l), plan=ex._plan)
    ex._replan = rp
    rp._initialized = True
    return rp


def _counts(st, replan):
    """[3, 2] {kept, total} the step kernel sums (gpu + kt [+ delta kept, skip units])."""
    c = st.gpu_ctr.cpu() + st.cpu_ctr.clone()
    if replan:
        c[:, 0] += st.delta_ctr[:, 0].cpu()
        c[:, 1] += st.skip_ctr.cpu()
    return c


def _check_counts(st_rp, st_base, tol_down=0.01):
    """gate/up masks see the layer input itself: bit-identical decisions, equal counts.  down's input is
    rejoin#1's bf16 activation, built from a different split of the same partials (delta + warm + cold
    instead of warm + cold), so a pair right at its threshold may flip: allow a small fraction."""
    a, b = _counts(st_rp, True), _counts(st_base, False)
    assert torch.equal(a[:2], b[:2]), f"gate/up counts differ: {a[:2].tolist()} vs {b[:2].tolist()}"
    assert a[2, 1] == b[2, 1], f"down totals differ: {a[2].tolist()} vs {b[2].tolist()}"
    assert abs(int(a[2, 0]) - int(b[2, 0])) <= tol_down * int(b[2, 1]) + 1, f"down {a[2].tolist()} vs {b[2].tolist()}"
    return int(a[2, 0]) - int(b[2, 0])


def _check_windows(ctrl_rp, ctrl_base, layer=0, rel_down=0.02):
    ra, rb = ctrl_rp.report()[layer], ctrl_base.report()[layer]
    assert ra["windows_done"] == rb["windows_done"] > 0
    for wa, wb in zip(ra["windows"], rb["windows"]):
        for p in ("gate", "up"):
            assert wa[p] == wb[p], (p, wa[p], wb[p])          # alpha and sparsity, exactly
        assert wa["down"]["alpha"] == pytest.approx(wb["down"]["alpha"], rel=rel_down)
    return ra


def _assert_floor(ex, layer=0):
    from sglang.srt.layers.moe.prism.turn_replan import THR_FLOOR

    for p, t in ex._cold.live_thr_tables(layer).items():
        assert float(t.min()) >= THR_FLOOR * (1 - 1e-6), f"kt {p} threshold below the floor: {float(t.min())}"


def _blocks(rp, layer, p):
    return list(rp.arenas[layer][p].content)


def _run(tmp_path, *, thr, zero=False, schedule, steps, async_apply, monkeypatch, seed=900, experts=None):
    """Drive both executors; schedule {step: blocks} migrates the re-plan executor before that step
    (async: the job's step boundaries are interleaved with the decode steps that follow)."""
    if async_apply:
        monkeypatch.setenv("SGLANG_PRISM_REPLAN_ASYNC_APPLY", "1")
    w = _weights()
    calib, cpath = _calib(tmp_path, thr, zero=zero)
    plan = _plan(BASE, cpath)
    ex, ctrl = _executor(plan, calib, w)
    base, ctrl_b = _executor(plan, calib, w)
    rp = _replanner(tmp_path, ex, ctrl, w)
    assert rp.opts.async_apply == async_apply
    st, st_b = ctrl.layer(0), ctrl_b.layer(0)
    job = None
    worst_down = 0
    seen_promoted = False
    for t in range(steps):
        if t in schedule:
            assert job is None, "schedule steps too close for the async apply"
            job = _make_job(rp, schedule[t], experts=range(g.E) if experts is None else experts)
        if job is not None:
            row = rp.apply_step_async(job) if async_apply else rp.apply_job(job)
            if row is not None:
                job = None
        seen_promoted |= bool(_blocks(rp, 0, "gate"))
        x, ids, wt = _inputs(1, seed + t)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        _close(a, b)
        worst_down = max(worst_down, abs(_check_counts(st, st_b)))
        _assert_floor(ex)
    assert job is None and seen_promoted
    rep = _check_windows(ctrl, ctrl_b)
    alphas = [wd["gate"]["alpha"] for wd in rep["windows"]]
    print(f"thr={thr} zero={zero} async={async_apply}: windows {rep['windows_done']}, gate alpha {alphas}, "
          f"worst down kept diff {worst_down}")
    return ex, base, rp, ctrl, ctrl_b


@cuda_required
@kt_required
@pytest.mark.parametrize("async_apply", [False, True])
def test_counts_alpha_outputs_match_replan_off(tmp_path, monkeypatch, async_apply):
    """Promote warm + cold blocks, move (demote one, keep one), re-promote, demote all, over 6 windows."""
    schedule = {0: PROMOTE, 8: (4,), 13: (2, 4), 18: ()}
    ex, base, rp, ctrl, ctrl_b = _run(tmp_path, thr=THR_MID, schedule=schedule, steps=6 * W,
                                      async_apply=async_apply, monkeypatch=monkeypatch)
    rep = ctrl.report()[0]
    assert rep["windows_done"] == 6
    # gate/up alpha must move every window and stay off the clamps (down's input, the activation, is far
    # larger than the calibration assumed, so its alpha runs up to alpha_max -- still compared above)
    alphas = [wd[p]["alpha"] for wd in rep["windows"] for p in ("gate", "up")]
    assert len(set(alphas)) == len(alphas) and 0.25 < min(alphas) and max(alphas) < 4.0, f"weak test: {alphas}"
    assert all(not _blocks(rp, 0, p) for p in ("gate", "up", "down"))
    assert int(ctrl.layer(0).delta_ctr[:, 1].sum()) > 0, "the delta tier never ran masked"


@cuda_required
@kt_required
@pytest.mark.parametrize("zero", [False, True])
def test_floor_survives_rewrites_zero_thresholds(tmp_path, monkeypatch, zero):
    """Zero thresholds (slots whose budget clips to s = 0; zero=True: the hash layers' all-zero score
    tables too): kt keeps every live pair and must still skip the poisoned ones after every rewrite."""
    _run(tmp_path, thr=0.0, zero=zero, schedule={0: PROMOTE}, steps=3 * W, async_apply=False,
         monkeypatch=monkeypatch, seed=1300)


@cuda_required
@kt_required
def test_negative_control_floor_erased_double_counts(tmp_path):
    """The bug this guards against: a controller rewrite that drops kt's floor (calib * alpha = 0 at a
    zero slot) makes kt keep the NaN-poisoned cold pairs, computed again by the delta tier."""
    w = _weights()
    calib, cpath = _calib(tmp_path, 0.0)
    plan = _plan(BASE, cpath)
    ex, ctrl = _executor(plan, calib, w)
    base, _ = _executor(plan, calib, w)
    rp = _replanner(tmp_path, ex, ctrl, w)
    g._migrate(rp, PROMOTE)
    ctrl.layer(0).host_floor = 0.0              # what the controller did before (calib * alpha only)
    errs = []
    for t in range(2 * W):
        x, ids, wt = _inputs(1, 1500 + t)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        errs.append((a.float() - b.float()).abs().max().item() / (b.float().abs().max().item() + 1e-6))
    pre, post = errs[:W], errs[W:]              # the first rewrite (end of step W-1) drops the floor
    print(f"floor erased: max|a-b|/max|b| before {max(pre):.3e}, after min {min(post):.3e}")
    assert max(pre) < 2e-2                       # the bf16 partial split only
    assert min(post) > 3 * max(pre) and min(post) > 5e-2, (pre, post)


@cuda_required
@kt_required
def test_empty_delta_tier_bit_identical_with_controller(tmp_path):
    """Nothing promoted: output, counts and alpha equal the re-plan-off executor bit for bit (the masked
    delta tier with no rows adds an exact zero and counts nothing)."""
    w = _weights()
    calib, cpath = _calib(tmp_path, THR_MID)
    plan = _plan(BASE, cpath)
    ex, ctrl = _executor(plan, calib, w)
    base, ctrl_b = _executor(plan, calib, w)
    _replanner(tmp_path, ex, ctrl, w)
    for t in range(3 * W):
        x, ids, wt = _inputs(1, 1700 + t)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert torch.equal(a, b)
        assert torch.equal(_counts(ctrl.layer(0), True), _counts(ctrl_b.layer(0), False))
    assert ctrl.report() == ctrl_b.report()
    _assert_floor(ex)


@cuda_required
@kt_required
def test_fully_promoted_experts_warm_skip(tmp_path, monkeypatch):
    """Every non-hot block of experts 1..4 promoted: they leave the warm GEMV (dummy id E, which reads the
    live table's row E) while kt keeps scanning them (KT_SKIP=0); the warm part of their rows comes from
    the skip table.  Then demoted again."""
    ex, base, rp, ctrl, ctrl_b = _run(tmp_path, thr=THR_MID, schedule={0: tuple(range(2, 16)), 8: ()},
                                      steps=4 * W, async_apply=False, monkeypatch=monkeypatch,
                                      experts=range(1, 5), seed=1900)
    st = ctrl.layer(0)
    assert int(st.skip_ctr.sum()) > 0, "skip units never added"
    assert not st.skip_units.any() and not rp._wskip[0][0].any()


@cuda_required
@kt_required
def test_warm_decode_tiers_read_the_live_table(tmp_path):
    """The warm decode tiers (with the dummy expert row) read the controller's live device table by
    pointer; the old private copy froze them at the calibrated thresholds."""
    from sglang.srt.layers.moe.prism.plan import Proj, Tier

    w = _weights()
    calib, cpath = _calib(tmp_path, THR_MID)
    ex, ctrl = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, ctrl, w)
    st = ctrl.layer(0)
    dt = rp._dtiers[0]
    gu, dn = dt.gateup[Tier.WARM], dt.down[Tier.WARM]
    for proj, spec in ((Proj.GATE, gu.gate_spec), (Proj.UP, gu.up_spec), (Proj.DOWN, dn.spec)):
        assert spec.thr.data_ptr() == st.device_table(proj).data_ptr(), proj
        assert spec.thr.shape[0] == g.E + 1
    for proj, spec in ((Proj.GATE, rp.tiers[0]["gateup"].gate_spec), (Proj.UP, rp.tiers[0]["gateup"].up_spec),
                       (Proj.DOWN, rp.tiers[0]["down"].spec)):
        assert spec.thr.data_ptr() == st.device_table(proj).data_ptr(), proj
        assert spec.ctr.data_ptr() == st.delta_counter(proj).data_ptr(), proj


@cuda_required
@kt_required
def test_cuda_graph_replay_across_migrations(tmp_path):
    """The re-plan executor replays one captured decode graph (masks, controller step and all) across
    migrations; the re-plan-off executor runs eagerly on the same inputs.  Counts and alpha match."""
    w = _weights(seed=4)
    calib, cpath = _calib(tmp_path, THR_MID)
    plan = _plan(BASE, cpath)
    ex, ctrl = _executor(plan, calib, w)
    base, ctrl_b = _executor(plan, calib, w)
    rp = _replanner(tmp_path, ex, ctrl, w)
    g._migrate(rp, (2,))
    x0, ids0, w0 = _inputs(1, 9)
    sx, sids, sw = x0.clone(), ids0.clone(), w0.clone()
    ex._force_graph_path = True
    for _ in range(2):                           # warm-up steps count: run them on both executors
        ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
        base.run_layer(0, x0, ids0, w0, swiglu_limit=10.0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
    st, st_b = ctrl.layer(0), ctrl_b.layer(0)
    for t in range(6 * W):
        if t == 6:
            g._migrate(rp, (4,))                 # warm block back, cold block 4 promoted
        if t == 14:
            g._migrate(rp, (2, 4))
        x, ids, wt = _inputs(1, 2100 + t)
        sx.copy_(x); sids.copy_(ids); sw.copy_(wt)
        graph.replay()
        b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        _close(out.clone(), b)
        _check_counts(st, st_b)
        _assert_floor(ex)
    _check_windows(ctrl, ctrl_b)


@cuda_required
@kt_required
def test_mask_stats_with_replan_and_controller(tmp_path):
    """mask_stats (eager diagnostic) recomputes masks from the calibration and the live host tables: with
    re-plan and the controller on it runs, stays enabled and reports promoted rows under their static
    tier (the mask decision, wherever the row is computed)."""
    w = _weights()
    calib, cpath = _calib(tmp_path, THR_MID)
    ex, ctrl = _executor(_plan(BASE, cpath), calib, w, mask_stats_path=tmp_path / "ms.json")
    rp = _replanner(tmp_path, ex, ctrl, w)
    g._migrate(rp, PROMOTE)
    for t in range(2 * W):
        x, ids, wt = _inputs(1, 2500 + t)
        ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
    torch.cuda.synchronize()
    ms = ex._mask_stats
    assert not ms.disabled and ms.tokens == 2 * W
    rep = ms.report()
    assert rep is not None
