"""turn_replan cold source, GPU: decode is bit-identical whether the promoted cold blocks were staged from kt's
cold slab or from the checkpoint, over a promote / demote cycle (the real staging path, the real kt cold
backend; 2 NUMA-node shards on a 2-node box)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_turn_replan_gpu as g  # noqa: E402
from test_turn_replan_cold_slab import S, write_ckpt  # noqa: E402

# (warm blocks 2-3, cold blocks 4-15 in the BASE plan); each step promotes some and demotes the rest
CYCLE = [(2, 4), (4, 5, 9, 15), (3, 10, 11), ()]


def _ckpt(tmp_path, w):
    from sglang.srt.layers.moe.prism.checkpoint_reader import e8m0_bytes

    return write_ckpt(tmp_path / "ckpt", {0: {"w13": w["w13"], "w2": w["w2"], "w13_scale": e8m0_bytes(w["w13_scale"]),
                                              "w2_scale": e8m0_bytes(w["w2_scale"])}})


def _replanner(tmp_path, ex, ckpt, source):
    from sglang.srt.layers.moe.prism.formats import MXFP4
    from sglang.srt.layers.moe.prism.turn_replan import TurnReplanner

    rp = TurnReplanner(g._asset(tmp_path), ckpt, "cuda", budget_bytes=64 * 3 * (16 * 512 + 512), num_layers=1,
                       num_experts=g.E, top_k=g.TOPK, hidden=g.H, inter=g.I, fmt=MXFP4,
                       settings=S(COLD_SOURCE=source))
    rp.register_layer(0, ex._tiers[0], ex._cold)
    ex._replan = rp
    rp._initialized = True
    return rp


def _staged_job(rp, blocks):
    """A job moving layer 0 to `blocks` of every expert, staged by the re-planner's own light staging."""
    from sglang.srt.layers.moe.prism.turn_replan import Job

    rp._seq += 1
    job = Job(seq=rp._seq, t_start=0.0, cold_source=rp.cold_source)
    nstage = {}
    for p in ("gate", "up", "down"):
        tgt = sorted((e, b) for e in range(g.E) for b in blocks)
        old = set(rp.arenas[0][p].content)
        job.target[(0, p)] = tgt
        job.removes[(0, p)] = sorted(old - set(tgt))
        job.adds[(0, p)] = [(e, b, j) for j, (e, b) in enumerate(sorted(set(tgt) - old))]
        nstage[p] = len(job.adds[(0, p)])
    job.staged = rp._staging_views(nstage, False)
    rp._stage_light(job)
    return job


@g.cuda_required
@g.kt_required
def test_decode_bit_identical_slab_vs_file_over_promote_demote(tmp_path):
    w = g._weights(seed=11)
    calib, cpath = g._calib(tmp_path, 0.05)
    ckpt = _ckpt(tmp_path, w)
    ex_s = g._executor(g._plan(g.BASE, cpath), calib, w)
    ex_f = g._executor(g._plan(g.BASE, cpath), calib, w)
    rp_s = _replanner(tmp_path, ex_s, ckpt, "auto")
    rp_f = _replanner(tmp_path, ex_f, ckpt, "file")
    assert (rp_s.cold_source, rp_f.cold_source) == ("slab", "file"), rp_s.cold_source_reason
    n_slab = 0
    for step, blocks in enumerate(CYCLE):
        js, jf = _staged_job(rp_s, blocks), _staged_job(rp_f, blocks)
        for p in ("gate", "up", "down"):
            assert torch.equal(js.staged[p][0], jf.staged[p][0]) and torch.equal(js.staged[p][1], jf.staged[p][1])
        n_slab += js.n_from_slab
        assert jf.n_from_slab == 0
        rp_s.apply_job(js)
        rp_f.apply_job(jf)
        for s in range(4):
            x, ids, wt = g._inputs(1, 1000 + 10 * step + s)
            a = ex_s.run_layer(0, x, ids, wt, swiglu_limit=10.0)
            b = ex_f.run_layer(0, x, ids, wt, swiglu_limit=10.0)
            torch.cuda.synchronize()
            assert torch.equal(a, b), f"step {step} ({blocks}) input {s}"
    # cold blocks promoted along the cycle: (4) + (5, 9, 15) + (10, 11), every expert, three projections
    assert n_slab == 6 * g.E * 3
    assert np.array_equal(rp_s.arenas[0]["gate"].codes.cpu().numpy(), rp_f.arenas[0]["gate"].codes.cpu().numpy())
