"""Reset with the kt expert mask (SGLANG_PRISM_REPLAN_KT_SKIP=1) and the threshold controller, GPU.

Own module so it runs in a fresh process, like test_turn_replan_skip_gpu.py (several kt instances created
and destroyed in one process can corrupt a later instance's skipped-expert partials).  The load-time fill
promotes every non-hot block of experts 1..4 (they leave the warm GEMV and kt, which then count nothing for
them); after demoting everything and decoding, a reset must give the fresh executor's state and the
same future outputs, counters and alpha bit for bit (test_turn_replan_reset_gpu.py).
"""
import pytest
import torch

import test_turn_replan_reset_gpu as r
from test_turn_replan_gpu import cuda_required, kt_required


@cuda_required
@kt_required
def test_reset_kt_skip_equals_fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_KT_SKIP", "1")
    a, b = r._pair(tmp_path, monkeypatch, True, False, fill=tuple(range(2, 16)), fill_experts=range(1, 5))
    assert a.rp._ktmask[0][1:5].all() and not a.rp._ktmask[0][5:].any()
    r._assert_same(a, b)
    r._sequence(a, 400, {1: ()}, 2 * r.tc.W + 1)          # everything demoted: kt mask cleared
    assert not a.rp._ktmask[0].any()
    out = a.rt.reset_state()
    assert out["replan"]["adds"] > 0
    assert a.rp._ktmask[0][1:5].all()
    r._assert_same(a, b)
    r._check_same_future(a, b, seed=8000)
