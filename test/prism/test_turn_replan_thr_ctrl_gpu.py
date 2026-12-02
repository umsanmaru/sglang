"""turn_replan x online threshold controller -- GPU parity (mxfp4 store, kt_tile_k2_mxfp4 cold, k2wl2).

Promoted rows are hot rows, also for the controller (thr_ctrl.py, "With the turn re-plan"): the delta
tier computes them densely and the controller counts them in neither kept nor total.  So the reference
of the re-plan executor is, phase by phase, an executor with the controller on and the static plan in
which the promoted blocks are hot.  Placement changes land on window boundaries; at each one the phase's
reference takes over the re-plan executor's controller state (alpha, live tables, token count, log), so
for the same decode inputs, at every step of the phase:
  * the {kept, total} counts the controller sees are equal (gate/up exactly; down up to the bf16
    rounding of its input, which goes through a different partial split -- see _check_counts);
  * alpha and the realized sparsity of every finished window are equal (gate/up exactly, same rule);
  * the outputs are equal up to the bf16 partial split (the same tolerance as test_turn_replan_gpu.py);
    with nothing promoted the outputs are bit-identical to the re-plan-off executor;
  * kt's thresholds stay >= THR_FLOOR through every controller rewrite (a zero threshold would make kt
    keep the NaN-poisoned pairs: rows computed twice -- negative control included).
With promoted rows the controller sees more kept rows than without re-plan and raises alpha for the
remaining host rows; once the host share of K is below the budget p it saturates at alpha_max.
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
ALPHA_MAX = 4.0
# Calibrated threshold of the parity runs: with the test inputs (x ~ N(0, 1/16), wn in [0.5, 1.5]) it masks
# roughly 40% of the warm/cold pairs, so the realized sparsity is near the budget P and alpha stays in range.
THR_MID = 0.3
NB = 512 // 32            # blocks per projection (K = 512 for gate/up/down)


def _ent(bands):
    from sglang.srt.layers.moe.prism.numa import numa_node_count

    nn = numa_node_count()
    shards = [[0, 0, 256], [1, 256, 512]] if nn >= 2 else [[0, 0, 512]]
    ent = {"bands": bands, "p": g.P, "lambda": g.LAM}
    if any(t == "cold" for _, _, t in bands):
        ent["cold_shards"] = shards
    return ent


def _plan(bands, calib_path, n_layers=1, overrides=None):
    from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static

    ent = _ent(bands)
    raw = {"schema_version": 2, "model_id": "test/tiny-mxfp4-replan-ctrl",
           "dims": dict(g.DIMS, num_layers=n_layers),
           "kernels": {"gpu_warm": "gemv_worklist_mxfp4", "cpu_cold": "kt_tile_k2_mxfp4"},
           "default": {"gate": dict(ent), "up": dict(ent), "down": dict(ent)},
           "sparsity": {"score": "k2wl2", "calib": {"path": calib_path, "sha256": "a" * 64},
                        "pmax": g.PMAX, "grid": g.GRID, "ng": g.NG, "renorm_it": g.RENORM,
                        "controller": {"window": W, "mu": MU, "alpha_min": 0.25, "alpha_max": ALPHA_MAX}}}
    if overrides:
        raw["overrides"] = overrides
    plan = parse_plan(raw)
    validate_static(plan)
    return plan


def _hot_bands(blocks):
    """BASE with the given 32-row blocks made hot."""
    tier = []
    for b in range(NB):
        r = 32 * b
        t = next(t for lo, hi, t in BASE if lo <= r < hi)
        tier.append("hot" if b in blocks else t)
    bands, start = [], 0
    for b in range(1, NB + 1):
        if b == NB or tier[b] != tier[start]:
            bands.append([32 * start, 32 * b, tier[start]])
            start = b
    return bands


def _hot_plan(cpath, blocks, experts):
    """The static plan in which `blocks` of `experts` are hot (the re-plan placement as a plan)."""
    blocks, experts = tuple(sorted(blocks)), tuple(experts)
    if not blocks:
        return _plan(BASE, cpath)
    if len(experts) == g.E:
        return _plan(_hot_bands(blocks), cpath)
    ent = _ent(_hot_bands(blocks))
    return _plan(BASE, cpath, overrides=[{"layer": 0, "expert": e, "gate": dict(ent), "up": dict(ent),
                                          "down": dict(ent)} for e in experts])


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
        rp.register_layer(l, ex._tiers[l], ex._cold, thr_state=ctrl.layer(l))
    ex._replan = rp
    rp._initialized = True
    return rp


def _counts(st, replan):
    """[3, 2] {kept, total} the step kernel sums: gpu + kt (re-plan: total - promoted units)."""
    c = st.gpu_ctr.cpu() + st.cpu_ctr.clone()
    if replan:
        c[:, 1] -= st.prom_ctr.cpu()
    return c


def _check_counts(a, b, tol_down=0.01):
    """a, b: [3, 2] counts (re-plan, reference).  gate/up masks see the layer input itself: bit-identical
    decisions, equal counts.  down's input is rejoin#1's bf16 activation, built from a different split of
    the same partials (delta + warm + cold instead of hot + warm + cold), so a pair right at its threshold
    may flip: allow a small fraction.  Returns the down kept difference."""
    assert torch.equal(a[:2], b[:2]), f"gate/up counts differ: {a[:2].tolist()} vs {b[:2].tolist()}"
    assert a[2, 1] == b[2, 1], f"down totals differ: {a[2].tolist()} vs {b[2].tolist()}"
    assert abs(int(a[2, 0]) - int(b[2, 0])) <= tol_down * int(b[2, 1]) + 1, f"down {a[2].tolist()} vs {b[2].tolist()}"
    return int(a[2, 0]) - int(b[2, 0])


def _check_windows(ctrl_rp, ctrl_ref, layer=0, rel_down=0.02):
    ra, rb = ctrl_rp.report()[layer], ctrl_ref.report()[layer]
    assert ra["windows_done"] == rb["windows_done"]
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


class _Tracker:
    """Phase-wise static-hot references of one re-plan executor (layer 0).

    start(blocks) at a window boundary: the reference executor of that placement (built once, reused)
    takes over the re-plan executor's controller state; step() runs it on the same inputs and compares
    the counts accumulated since the phase start, alpha and the live tables."""

    def __init__(self, ctrl, cpath, calib, w, experts):
        self.ctrl, self.cpath, self.calib, self.w = ctrl, cpath, calib, w
        self.experts = tuple(experts)
        self.refs = {}
        self.ref = None
        self.worst_down = 0
        self.phases = 0

    def start(self, blocks):
        key = tuple(sorted(blocks))
        if self.ref is not None:
            _check_windows(self.ctrl, self.ref[1])
        if key not in self.refs:
            self.refs[key] = _executor(_hot_plan(self.cpath, key, self.experts), self.calib, self.w)
        self.ref = self.refs[key]
        torch.cuda.synchronize()
        st, sr = self.ctrl.layer(0), self.ref[1].layer(0)
        assert int(st.tokens) % W == 0, f"placement changed inside a window (token {int(st.tokens)})"
        assert torch.equal(sr.calib_dev, st.calib_dev)       # the curves do not depend on the bands
        sr.alpha.copy_(st.alpha)
        sr.live_dev.copy_(st.live_dev)
        sr.live_host.copy_(st.live_dev.cpu())                 # the reference has no re-plan: no floor
        sr.tokens.copy_(st.tokens)
        sr.log.copy_(st.log)
        sr.windows_host.copy_(st.windows_host)
        sr.snap.copy_((sr.gpu_ctr.cpu() + sr.cpu_ctr).to(sr.snap.device))
        torch.cuda.synchronize()
        self.c0 = (_counts(st, True), _counts(sr, False))
        self.phases += 1

    def step(self, a, x, ids, wt, out_tol=1e-2):
        b = self.ref[0].run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        _close(a, b, out_tol)
        st, sr = self.ctrl.layer(0), self.ref[1].layer(0)
        d = _check_counts(_counts(st, True) - self.c0[0], _counts(sr, False) - self.c0[1])
        self.worst_down = max(self.worst_down, abs(d))
        assert torch.equal(st.alpha[:2], sr.alpha[:2]), (st.alpha.tolist(), sr.alpha.tolist())
        assert float(st.alpha[2]) == pytest.approx(float(sr.alpha[2]), rel=0.02)
        assert torch.equal(st.live_dev[:2], sr.live_dev[:2])

    def finish(self):
        return _check_windows(self.ctrl, self.ref[1])


def _run(tmp_path, *, thr, zero=False, schedule, steps, async_apply, monkeypatch, seed=900, experts=None,
         with_off=False, on_step=None):
    """schedule {step: blocks}: the re-plan executor holds that placement (blocks of `experts`) from that
    step on -- a window boundary.  Sync apply runs the job right before that step; async apply starts it
    one step earlier, so the build overlaps the previous decode step and the flip lands on the boundary.
    Every step is compared with the phase's static-hot reference (_Tracker); with_off also runs the
    re-plan-off executor (BASE plan, controller on) and returns its controller."""
    if async_apply:
        monkeypatch.setenv("SGLANG_PRISM_REPLAN_ASYNC_APPLY", "1")
    experts = range(g.E) if experts is None else experts
    w = _weights()
    calib, cpath = _calib(tmp_path, thr, zero=zero)
    plan = _plan(BASE, cpath)
    ex, ctrl = _executor(plan, calib, w)
    off = _executor(plan, calib, w) if with_off else None
    rp = _replanner(tmp_path, ex, ctrl, w)
    assert rp.opts.async_apply == async_apply
    tr = _Tracker(ctrl, cpath, calib, w, experts)
    assert all(s % W == 0 for s in schedule)

    def finish(job):
        while True:
            row = rp.apply_step_async(job) if async_apply else rp.apply_job(job)
            if row is not None:
                return

    want = ()
    if 0 in schedule:
        finish(_make_job(rp, schedule[0], experts=experts))
        want = schedule[0]
    job = None
    for t in range(steps):
        nxt = t + 1 if async_apply else t
        if t > 0 or not async_apply:
            if nxt in schedule and nxt > 0:
                assert job is None, "schedule steps too close for the async apply"
                job = _make_job(rp, schedule[nxt], experts=experts)
        if job is not None:
            row = rp.apply_step_async(job) if async_apply else rp.apply_job(job)
            if row is not None:
                job = None
        if t in schedule:
            want = schedule[t]
        for p in ("gate", "up", "down"):
            assert set(_blocks(rp, 0, p)) == {(e, b) for e in experts for b in want}, (t, p)
        if t == 0 or t in schedule:
            tr.start(want)
        x, ids, wt = _inputs(1, seed + t)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        if off is not None:
            off[0].run_layer(0, x, ids, wt, swiglu_limit=10.0)
        tr.step(a, x, ids, wt)
        _assert_floor(ex)
        if on_step is not None:
            on_step(t, rp, ctrl)
    assert job is None
    rep = tr.finish()
    alphas = [(round(wd["gate"]["alpha"], 4), round(wd["up"]["alpha"], 4)) for wd in rep["windows"]]
    print(f"thr={thr} zero={zero} async={async_apply}: windows {rep['windows_done']}, phases {tr.phases}, "
          f"(gate, up) alpha {alphas}, worst down kept diff {tr.worst_down}")
    return ex, rp, ctrl, (off[1] if off is not None else None)


@cuda_required
@kt_required
@pytest.mark.parametrize("async_apply", [False, True])
def test_counts_alpha_outputs_match_static_hot(tmp_path, monkeypatch, async_apply):
    """Promote warm + cold blocks, move (demote one, keep one), re-promote, demote all, over 6 windows; the
    re-plan-off executor shows that promoted rows raise alpha (more kept rows, the same budget)."""
    schedule = {0: PROMOTE, 2 * W: (4,), 3 * W: (2, 4), 5 * W: ()}
    ex, rp, ctrl, ctrl_off = _run(tmp_path, thr=THR_MID, schedule=schedule, steps=6 * W,
                                  async_apply=async_apply, monkeypatch=monkeypatch, with_off=True)
    rep, off = ctrl.report()[0], ctrl_off.report()[0]
    assert rep["windows_done"] == off["windows_done"] == 6
    # gate/up alpha must move every window and stay off the clamps (down's input, the activation, is far
    # larger than the calibration assumed, so its alpha runs up to alpha_max -- still compared above)
    alphas = [wd[p]["alpha"] for wd in rep["windows"] for p in ("gate", "up")]
    assert len(set(alphas)) == len(alphas) and 0.25 < min(alphas) and max(alphas) < ALPHA_MAX, f"weak test: {alphas}"
    # first window (PROMOTE held, same start): the promoted rows' masked pairs are kept -> lower realized
    # sparsity -> higher alpha than without re-plan
    for p in ("gate", "up"):
        wr, wo = rep["windows"][0][p], off["windows"][0][p]
        assert wr["sparsity"] < wo["sparsity"] and wr["alpha"] > wo["alpha"], (p, wr, wo)
    print("re-plan vs off (gate alpha):", [(round(a["gate"]["alpha"], 4), round(b["gate"]["alpha"], 4))
                                         for a, b in zip(rep["windows"], off["windows"])])
    assert all(not _blocks(rp, 0, p) for p in ("gate", "up", "down"))
    assert int(ctrl.layer(0).prom_ctr.sum()) > 0, "promoted units never taken off total"
    assert not ctrl.layer(0).prom_units.any()


@cuda_required
@kt_required
@pytest.mark.parametrize("blocks,saturates", [(tuple(range(2, 6)), False), (tuple(range(2, 10)), True)])
def test_alpha_saturates_when_host_share_below_budget(tmp_path, monkeypatch, blocks, saturates):
    """Host share of K = 1 - hot/K - promoted/K bounds the realized sparsity d.  BASE: 64 hot rows of 512.
    Blocks 2..5 promoted: host share 0.625 > p = 0.5, the controller holds d near p.  Blocks 2..9: host
    share 0.375 < p, d <= 0.375 every window, so alpha grows by >= (1 + mu (p - 0.375)) per window and
    clamps at alpha_max.  Both match the static-hot reference step by step."""
    ex, rp, ctrl, _ = _run(tmp_path, thr=THR_MID, schedule={0: blocks}, steps=12 * W, async_apply=False,
                           monkeypatch=monkeypatch, seed=4100)
    host = 1 - 64 / 512 - 32 * len(blocks) / 512
    rep = ctrl.report()[0]
    for p in ("gate", "up"):
        ws = [wd[p] for wd in rep["windows"]]
        print(p, "host share", host, "(alpha, d):", [(round(x["alpha"], 3), round(x["sparsity"], 3)) for x in ws])
        assert all(x["sparsity"] <= host + 1e-6 for x in ws)
        if saturates:
            assert ws[-1]["alpha"] == ALPHA_MAX and ws[-2]["alpha"] == ALPHA_MAX, ws
        else:
            assert max(x["alpha"] for x in ws) < ALPHA_MAX
            assert abs(ws[-1]["sparsity"] - g.P) < 0.1, ws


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
    ex, ctrl = _executor(_plan(BASE, cpath), calib, w)
    ref, _ = _executor(_hot_plan(cpath, PROMOTE, range(g.E)), calib, w)
    rp = _replanner(tmp_path, ex, ctrl, w)
    g._migrate(rp, PROMOTE)
    ctrl.layer(0).host_floor = 0.0              # what the controller did before (calib * alpha only)
    errs = []
    for t in range(2 * W):
        x, ids, wt = _inputs(1, 1500 + t)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = ref.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        errs.append((a.float() - b.float()).abs().max().item() / (b.float().abs().max().item() + 1e-6))
    pre, post = errs[:W], errs[W:]              # the first rewrite (end of step W-1) drops the floor
    print(f"floor erased: max|a-b|/max|b| before {max(pre):.3e}, after min {min(post):.3e}")
    assert max(pre) < 2e-2                       # the bf16 partial split only
    assert min(post) > 3 * max(pre) and min(post) > 5e-2, (pre, post)


@cuda_required
@kt_required
def test_empty_delta_tier_bit_identical_with_controller(tmp_path):
    """Nothing promoted: output, counts and alpha equal the re-plan-off executor bit for bit (the delta
    tier with no rows adds an exact zero and counts nothing; prom_units are zero)."""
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
    live table's row E) while kt keeps scanning them (KT_SKIP=0): only their cold rows are in prom_units.
    The reference makes those experts fully hot.  Then demoted again."""
    seen = []

    def on_step(t, rp, ctrl):
        pu = ctrl.layer(0).prom_units
        if t < 2 * W:
            assert rp._wskip[0][0][1:5].all() and rp._wskip[0][1][1:5].all()
            assert pu[:, 1:5].eq(12 * 16).all() and not pu[:, 0].any() and not pu[:, 5:].any(), pu.tolist()
            seen.append(t)

    ex, rp, ctrl, _ = _run(tmp_path, thr=THR_MID, schedule={0: tuple(range(2, 16)), 2 * W: ()},
                           steps=4 * W, async_apply=False, monkeypatch=monkeypatch,
                           experts=range(1, 5), seed=1900, on_step=on_step)
    st = ctrl.layer(0)
    assert seen and int(st.prom_ctr.sum()) > 0, "promoted units never taken off total"
    assert not st.prom_units.any() and not rp._wskip[0][0].any()


@cuda_required
@kt_required
def test_warm_decode_tiers_read_the_live_table(tmp_path):
    """The warm decode tiers (with the dummy expert row) read the controller's live device table by
    pointer; the old private copy froze them at the calibrated thresholds.  The delta tier is dense."""
    from sglang.srt.layers.moe.prism.plan import Proj, Tier
    from sglang.srt.layers.moe.prism.tiers import ResidentGateUp, ResidentTier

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
    assert type(rp.tiers[0]["gateup"]) is ResidentGateUp and type(rp.tiers[0]["down"]) is ResidentTier


@cuda_required
@kt_required
def test_cuda_graph_replay_across_migrations(tmp_path):
    """The re-plan executor replays one captured decode graph (masks, controller step and all) across
    migrations at window boundaries; the static-hot references run eagerly on the same inputs."""
    w = _weights(seed=4)
    calib, cpath = _calib(tmp_path, THR_MID)
    ex, ctrl = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, ctrl, w)
    tr = _Tracker(ctrl, cpath, calib, w, range(g.E))
    g._migrate(rp, (2,))
    tr.start((2,))
    x0, ids0, w0 = _inputs(1, 9)
    sx, sids, sw = x0.clone(), ids0.clone(), w0.clone()
    ex._force_graph_path = True
    for _ in range(2):                           # warm-up steps count: run them on both executors
        a = ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
        tr.step(a, x0, ids0, w0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
    for t in range(6 * W):
        if t == 6:                               # token 8: warm block back, cold block 4 promoted
            g._migrate(rp, (4,))
            tr.start((4,))
        if t == 14:                              # token 16
            g._migrate(rp, (2, 4))
            tr.start((2, 4))
        x, ids, wt = _inputs(1, 2100 + t)
        sx.copy_(x); sids.copy_(ids); sw.copy_(wt)
        graph.replay()
        tr.step(out.clone(), x, ids, wt)
        _assert_floor(ex)
    tr.finish()
    assert tr.phases == 3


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
