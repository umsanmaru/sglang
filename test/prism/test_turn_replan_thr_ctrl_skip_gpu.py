"""turn_replan x threshold controller with the kt expert mask (SGLANG_PRISM_REPLAN_KT_SKIP=1), GPU.

Own module so it runs in a fresh process, like test_turn_replan_skip_gpu.py (several kt instances
created and destroyed in one process). Every non-hot block of experts 1..4 is promoted: they leave the
warm GEMV (dummy id) and kt (expert mask), so neither static tier scans their rows and nothing is taken
off total (prom_units stay 0 for them). Counts, alpha and outputs must match the static plan with those
experts fully hot, through a promote -> demote -> promote cycle.
"""
import pytest

from test_turn_replan_gpu import cuda_required, kt_required
from test_turn_replan_thr_ctrl_gpu import THR_MID, W, _run


@cuda_required
@kt_required
@pytest.mark.parametrize("async_apply", [False, True])
def test_kt_skip_counts_alpha_outputs_match_static_hot(tmp_path, monkeypatch, async_apply):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_KT_SKIP", "1")
    full = tuple(range(2, 16))
    ex, rp, ctrl, _ = _run(tmp_path, thr=THR_MID, schedule={0: full, 2 * W: (), 3 * W: full},
                           steps=5 * W, async_apply=async_apply, monkeypatch=monkeypatch,
                           experts=range(1, 5), seed=3100)
    assert rp._ktmask[0][1:5].all() and not rp._ktmask[0][5:].any() and not rp._ktmask[0][0]
    assert rp._wskip[0][0][1:5].all() and rp._wskip[0][1][1:5].all()
    st = ctrl.layer(0)
    # both static tiers skip experts 1..4 entirely: no promoted row of theirs is scanned
    assert not st.prom_units.any() and int(st.prom_ctr.sum()) == 0
