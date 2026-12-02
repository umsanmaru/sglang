"""turn_replan prefill from VRAM (SGLANG_PRISM_REPLAN_PREFILL_VRAM=1) -- GPU tests, written for phase B (not run
yet).  Same fixtures as test_turn_replan_gpu.py (mxfp4 store, kt cold on the CPU for prefill, k2wl2).

Contract checked here:
  * the path is taken for grouped prefill calls (rp.n_prefill_vram counts them);
  * pairs of experts that are NOT fully promoted are bit-identical to the base-plan prefill (their warm / cold /
    hot partials are produced by the same kernels over the same rows; the extra delta partial is exactly 0);
  * pairs of fully promoted experts differ only by bf16 rounding of the partials (one delta partial instead of
    warm + cold partials): within the decode parity tolerance (max|a-b| / max|b| < 1e-2) of both the base plan
    and the static plan that holds those rows hot;
  * an apply between two prefill chunks (sync, and async with a build in flight) gives each chunk the set that
    matches the arena it reads;
  * the kt expert mask is the prefill copy only: decode after a prefill is bit-identical to decode before it.
"""
import pytest
import torch

import test_turn_replan_gpu as g
from test_turn_replan_gpu import (BASE, _calib, _close, _executor, _inputs, _make_job, _plan, _replanner, _weights,
                                  cuda_required, kt_required)

HOST_BLOCKS = tuple(range(2, 16))
COLD_GPU_MIN_M = 16       # cold on the GPU view for grouped prefill: the only cold path an expert can leave


def _executor_cg(plan, calib, w, layers=(0,)):
    """test_turn_replan_gpu._executor with the cold GPU view on (cold_gpu_min_m = 16)."""
    import copy
    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
    from sglang.srt.layers.moe.prism.executor import PrismExecutor
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.resources import ExecutionResources, ResourceSpec
    from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

    calib = copy.deepcopy(calib)
    cold = KtColdBackend(plan, max_tokens=g.MAX_TOKENS, num_numa_nodes=numa_node_count(), cpuinfer_threads=4,
                         gpu_view_device=torch.device("cuda"))
    cold.keep_replan_index = True
    spec = ResourceSpec.from_plan(plan, max_tokens=g.MAX_TOKENS, device=torch.device("cuda"))
    ex = PrismExecutor(plan, ExecutionResources(spec), cold, cold_gpu_min_m=COLD_GPU_MIN_M)
    for l in layers:
        prepared = prepare_layer_weights(l, plan=plan, calib=calib, device=torch.device("cuda"), **w)
        cold.load_layer(l, prepared.cold, prepared.thr)
        ex.register_layer(l, prepared)
    return ex       # BASE: blocks 0-1 hot, 2-3 warm, 4-15 cold (K = 512)


@pytest.fixture(autouse=True)
def _pv_env(monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_PREFILL_VRAM", "1")


def _job_mixed(rp, full, partial, layers=(0,)):
    """Target: every host block of `full` experts, only block 2 of `partial` experts."""
    from sglang.srt.layers.moe.prism.turn_replan import Job
    job = Job(seq=rp._seq + 1, t_start=0.0); rp._seq += 1
    for p in ("gate", "up", "down"):
        cs, ss, n = [], [], 0
        for l in layers:
            tgt = sorted([(e, b) for e in full for b in HOST_BLOCKS] + [(e, 2) for e in partial])
            assert len(tgt) <= rp.cap[p], "target exceeds the delta arena of the fixture"
            old = set(rp.arenas[l][p].content)
            job.target[(l, p)] = tgt
            job.removes[(l, p)] = sorted(old - set(tgt))
            adds = sorted(set(tgt) - old)
            job.adds[(l, p)] = [(e, b, n + j) for j, (e, b) in enumerate(adds)]
            n += len(adds)
            for e, b in adds:
                c, s = rp.reader.blocks(l, e, p, [b]); cs.append(c); ss.append(s)
        job.staged[p] = ((torch.cat(cs).pin_memory(), torch.cat(ss).pin_memory()) if cs else
                         (torch.empty(1, 16, rp.N[p], dtype=torch.uint8).pin_memory(),
                          torch.empty(1, 1, rp.N[p], dtype=torch.uint8).pin_memory()))
    return job


def _prefill(ex, rp, m, seed, ids=None):
    x, ids_, wt = _inputs(m, seed)
    if ids is not None:
        ids_ = ids
    rp.on_prefill_start()                       # what the executor does at the first MoE layer of a prefill
    out = ex.run_layer(0, x, ids_, wt, swiglu_limit=10.0)
    rp.turn_enabled = False
    rp.on_prefill_end()
    return x, ids_, wt, out


def _ids_within(experts, m, seed):
    gen = torch.Generator().manual_seed(seed)
    ex = torch.as_tensor(list(experts))
    return torch.stack([ex[torch.randperm(len(ex), generator=gen)[:g.TOPK]] for _ in range(m)]).cuda()


@cuda_required
@kt_required
def test_prefill_vram_promoted_experts_within_tolerance(tmp_path):
    """Tokens routed only to fully promoted experts (the fixture's arena holds 4 of them): the path is taken
    and the output is within the decode parity tolerance of the base prefill."""
    w = _weights(seed=11)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor_cg(_plan(BASE, cpath), calib, w)
    base = _executor_cg(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    full = range(g.E // 2)
    rp.apply_job(_job_mixed(rp, full=full, partial=()))
    assert set(rp._pv_host[0].nonzero()[0].tolist()) == set(full)
    for m in (3, 40):
        n0 = getattr(rp, "n_prefill_vram", 0)
        x, ids, wt, a = _prefill(ex, rp, m, 1100 + m, ids=_ids_within(full, m, 1100 + m))
        torch.cuda.synchronize()
        if m >= max(ex._grouped_min_m, COLD_GPU_MIN_M):
            assert rp.n_prefill_vram == n0 + 1
        _close(a, base.run_layer(0, x, ids, wt, swiglu_limit=10.0))


@cuda_required
@kt_required
def test_prefill_vram_other_experts_bit_identical(tmp_path):
    w = _weights(seed=12)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor_cg(_plan(BASE, cpath), calib, w)
    base = _executor_cg(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    full, partial = range(g.E // 2), range(g.E // 2, g.E)
    rp.apply_job(_job_mixed(rp, full=full, partial=partial))
    assert set(rp._pv_host[0].nonzero()[0].tolist()) == set(full)
    m = 40
    ids = _ids_within(partial, m, 5)                      # no fully promoted expert routed
    x, ids, wt, a = _prefill(ex, rp, m, 1200, ids=ids)
    b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
    torch.cuda.synchronize()
    assert torch.equal(a, b), "pairs of non-promoted experts must be bit-identical to the base prefill"
    x, ids, wt, a = _prefill(ex, rp, m, 1201)              # mixed routing
    torch.cuda.synchronize()
    _close(a, base.run_layer(0, x, ids, wt, swiglu_limit=10.0))


@cuda_required
@kt_required
@pytest.mark.parametrize("async_apply", [False, True])
def test_prefill_vram_apply_between_chunks(tmp_path, monkeypatch, async_apply):
    if async_apply:
        monkeypatch.setenv("SGLANG_PRISM_REPLAN_ASYNC_APPLY", "1")
    w = _weights(seed=13)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor_cg(_plan(BASE, cpath), calib, w)
    base = _executor_cg(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    rp.apply_job(_job_mixed(rp, full=(0, 1, 2), partial=(3,)))
    m = 40

    def chunk(seed):
        S = set(rp._pv_host[0].nonzero()[0].tolist())
        others = [e for e in range(g.E) if e not in S]
        x, ids, wt, a = _prefill(ex, rp, m, seed, ids=_ids_within(others, m, seed))
        b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert torch.equal(a, b)
        x, ids, wt, a = _prefill(ex, rp, m, seed + 1)
        torch.cuda.synchronize()
        _close(a, base.run_layer(0, x, ids, wt, swiglu_limit=10.0))

    chunk(1300)                                           # chunk A with S = {0, 1, 2}
    job = _job_mixed(rp, full=(1, 2, 5), partial=(0,))    # expert 0 demoted, 5 fully promoted
    if async_apply:
        step = 0
        while True:
            row = rp.apply_step_async(job)
            chunk(1310 + 10 * step)                       # a chunk between every boundary (build in flight)
            step += 1
            if row is not None:
                break
    else:
        rp.apply_job(job)
    assert set(rp._pv_host[0].nonzero()[0].tolist()) == {1, 2, 5}
    chunk(1400)                                           # chunk B with the new set


@cuda_required
@kt_required
def test_prefill_kt_mask_does_not_leak_into_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_KT_SKIP", "0")   # (the default) decode mask must stay all-zero
    w = _weights(seed=14)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    rp.apply_job(_job_mixed(rp, full=range(g.E // 2), partial=()))
    xd, idsd, wd = _inputs(1, 1500)
    before = ex.run_layer(0, xd, idsd, wd, swiglu_limit=10.0).clone()
    _prefill(ex, rp, 40, 1501)
    assert int(rp._ktmask[0].sum()) == 0
    after = ex.run_layer(0, xd, idsd, wd, swiglu_limit=10.0)
    torch.cuda.synchronize()
    assert torch.equal(before, after)


@cuda_required
@kt_required
def test_prefill_vram_declined_when_kt_computes_cold(tmp_path):
    """Cold on the CPU (kt) and every expert has cold rows: nothing can move, prefill == base bit for bit."""
    w = _weights(seed=15)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor(_plan(BASE, cpath), calib, w)
    base = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    rp.apply_job(_job_mixed(rp, full=range(g.E // 2), partial=()))
    n0 = getattr(rp, "n_prefill_vram", 0)
    x, ids, wt, a = _prefill(ex, rp, 40, 1600)
    b = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
    torch.cuda.synchronize()
    assert getattr(rp, "n_prefill_vram", 0) == n0 and torch.equal(a, b)
