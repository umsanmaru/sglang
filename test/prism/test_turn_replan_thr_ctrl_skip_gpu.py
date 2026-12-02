"""turn_replan x threshold controller with the kt expert mask (SGLANG_PRISM_REPLAN_KT_SKIP=1), GPU.

Own module so it runs in a fresh process, like test_turn_replan_skip_gpu.py (several kt instances
created and destroyed in one process). Every non-hot block of experts 1..4 is promoted: they leave the
warm GEMV (dummy id) and kt (expert mask), so neither static tier counts their rows; the re-planner's
skip table supplies them. Counts, alpha and outputs must match the re-plan-off executor, through a
promote -> demote -> promote cycle.
"""
import pytest

from test_turn_replan_gpu import cuda_required, kt_required
from test_turn_replan_thr_ctrl_gpu import THR_MID, W, _run


@cuda_required
@kt_required
@pytest.mark.parametrize("async_apply", [False, True])
def test_kt_skip_counts_alpha_outputs_match_replan_off(tmp_path, monkeypatch, async_apply):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_KT_SKIP", "1")
    ex, base, rp, ctrl, ctrl_b = _run(tmp_path, thr=THR_MID, schedule={0: tuple(range(2, 16)), 8: (), 12: tuple(range(2, 16))},
                                      steps=5 * W, async_apply=async_apply, monkeypatch=monkeypatch,
                                      experts=range(1, 5), seed=3100)
    assert rp._ktmask[0][1:5].all() and not rp._ktmask[0][5:].any() and not rp._ktmask[0][0]
    st = ctrl.layer(0)
    # kt part of the skip table: every cold block of experts 1..4 (12 blocks x 16 pairs) per projection
    assert st.skip_units[:, 1].tolist() == [(2 + 12) * 16] * 3
    assert int(st.skip_ctr.sum()) > 0
