"""turn_replan whole-expert skip (GPU): own module so it runs in a fresh process.

Run alone (one parametrization per process): several kt instances created and destroyed in one process
can leave stale state that corrupts a later instance's skipped-expert partials; production keeps one
long-lived kt backend per layer, so the check is done in isolation."""
import pytest
import torch

from test_turn_replan_gpu import (BASE, DIMS, GRID, LAM, NG, P, PMAX, RENORM, _calib, _close, _executor,  # noqa: F401
                                  _inputs, _migrate, _plan, _replanner, _weights, cuda_required, kt_required)


@cuda_required
@kt_required
@pytest.mark.parametrize("thr", [0.05])
def test_whole_expert_promotion_skips_warm_and_kt(tmp_path, monkeypatch, thr):
    """Every non-hot block of experts 1..4 promoted (not expert 0: kt needs it to keep cold rows): those
    experts leave the warm GEMV (dummy id) and kt (expert mask).  Decode is bit-identical to the same
    placement served by the poison path alone (the mechanism validated above) and matches the static plan
    where they are all-hot; prefill (masks off, delta off) is bit-identical to the base plan.
    The kt expert mask is opt-in (SGLANG_PRISM_REPLAN_KT_SKIP, default off: a no-op on the MXFP4 tile cold
    class in the current kt build, so this checks only that setting it changes nothing)."""
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_KT_SKIP", "1")
    w = _weights()
    calib, cpath = _calib(tmp_path, thr)
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static
    nn = numa_node_count()
    shards = [[0, 0, 256], [1, 256, 512]] if nn >= 2 else [[0, 0, 512]]
    ent = {"bands": BASE, "cold_shards": shards, "p": P, "lambda": LAM}
    hot = {"bands": [[0, 512, "hot"]], "cold_shards": [], "p": P, "lambda": LAM}
    raw = {"schema_version": 2, "model_id": "t", "dims": dict(DIMS),
           "kernels": {"gpu_warm": "gemv_worklist_mxfp4", "cpu_cold": "kt_tile_k2_mxfp4"},
           "default": {"gate": dict(ent), "up": dict(ent), "down": dict(ent)},
           "overrides": [{"layer": 0, "expert": e, "gate": hot, "up": hot, "down": hot} for e in range(1, 5)],
           "sparsity": {"score": "k2wl2", "calib": {"path": cpath, "sha256": "a" * 64},
                        "pmax": PMAX, "grid": GRID, "ng": NG, "renorm_it": RENORM}}
    pl = parse_plan(raw); validate_static(pl)
    ref = _executor(pl, calib, w)
    exs = {}
    for mode in ("skip", "poison_only"):
        ex = _executor(_plan(BASE, cpath), calib, w)
        rp = _replanner(tmp_path, ex, w)
        _migrate(rp, tuple(range(2, 16)), experts=range(1, 5))
        if mode == "poison_only":
            rp._ktmask[0].zero_(); rp._wskip[0][0].zero_(); rp._wskip[0][1].zero_()
        exs[mode] = (ex, rp)
    ex, rp = exs["skip"]
    sgu, sdn = rp._wskip[0]
    assert sgu[1:5].all() and sdn[1:5].all() and not sgu[5:].any() and not sgu[0]
    assert rp._ktmask[0][1:5].all() and not rp._ktmask[0][5:].any() and not rp._ktmask[0][0]
    for s in range(6):
        x, ids, wt = _inputs(1, 600 + s)
        r = ref.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = exs["poison_only"][0].run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert torch.equal(a, b), "skip must equal the poison path bit for bit"
        _close(a, r)
    base = _executor(_plan(BASE, cpath), calib, w)
    rp._initialized = False                      # no job from on_prefill_end in this test
    rp.enabled = False
    rp.on_prefill_start()
    assert not rp._ktmask[0].any()
    for m in (3, 40):
        x, ids, wt = _inputs(m, 700 + m)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        c = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert torch.equal(a, c), "prefill must not see the re-plan (kt masks off)"
    rp.on_prefill_end()
    assert rp._ktmask[0][1:5].all()
