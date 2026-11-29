"""expert_pool GPU parity: a decode layer with experts in the pool == a static plan where those
experts are all-hot, before and after a migration, eager and under CUDA-graph replay."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from mxfp4_ref import random_expert_ckpt  # noqa: E402

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

E, H, I, TOPK, MAX_TOKENS = 8, 256, 128, 2, 64
DIMS = {"hidden_size": H, "intermediate_size": I, "num_layers": 1, "num_experts": E,
        "top_k": TOPK, "dtype": "bfloat16"}
BASE_GU = [[0, 64, "hot"], [64, 256, "warm"]]
BASE_DN = [[0, 32, "hot"], [32, 128, "warm"]]


def _plan(all_hot=()):
    from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static

    ov = [{"layer": 0, "expert": e,
           "gate": {"bands": [[0, H, "hot"]], "cold_shards": []},
           "up": {"bands": [[0, H, "hot"]], "cold_shards": []},
           "down": {"bands": [[0, I, "hot"]], "cold_shards": []}} for e in all_hot]
    raw = {"schema_version": 1, "model_id": "test/tiny-mxfp4", "dims": dict(DIMS),
           "kernels": {"gpu_warm": "gemv_worklist_mxfp4", "cpu_cold": "kt_amx_bf16"},
           "default": {"gate": {"bands": BASE_GU, "cold_shards": []},
                       "up": {"bands": list(BASE_GU), "cold_shards": []},
                       "down": {"bands": BASE_DN, "cold_shards": []}},
           "overrides": ov}
    plan = parse_plan(raw)
    validate_static(plan)
    return plan


def _weights(seed=1):
    g = torch.Generator().manual_seed(seed)
    c13, s13, c2, s2 = [], [], [], []
    for _ in range(E):
        c, s = random_expert_ckpt(2 * I, H, g, exact=False); c13.append(c); s13.append(s)
        c, s = random_expert_ckpt(H, I, g, exact=False); c2.append(c); s2.append(s)
    to_f32 = lambda s: torch.ldexp(torch.ones(s.shape), s.int() - 127)
    return SimpleNamespace(w13=torch.stack(c13), w2=torch.stack(c2),
                           w13_scale=to_f32(torch.stack(s13)), w2_scale=to_f32(torch.stack(s2)))


def _executor(plan, full, pool=None):
    from sglang.srt.layers.moe.prism.executor import PrismExecutor
    from sglang.srt.layers.moe.prism.resources import ExecutionResources, ResourceSpec
    from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

    prepared = prepare_layer_weights(0, full.w13, full.w2, plan, device=torch.device("cuda"),
                                     w13_scale=full.w13_scale, w2_scale=full.w2_scale)
    spec = ResourceSpec.from_plan(plan, max_tokens=MAX_TOKENS, device=torch.device("cuda"))
    ex = PrismExecutor(plan, ExecutionResources(spec), None, expert_pool=pool)
    ex.register_layer(0, prepared)
    return ex


class _Reader:
    def __init__(self, full):
        self.full = full

    def expert(self, l, e):
        from sglang.srt.layers.moe.prism.expert_pool import expert_from_full
        return {p: (c.clone(), s.clone()) for p, (c, s) in expert_from_full(self.full, I, e).items()}


def _pool(full, initial):
    from sglang.srt.layers.moe.prism.expert_pool import ExpertPool, expert_from_full
    from sglang.srt.layers.moe.prism.formats import MXFP4

    prior = np.full((1, E), 1e-3); prior[0, list(initial)] = 1.0
    pool = ExpertPool(1, E, TOPK, H, I, len(initial), torch.device("cuda"), prior=prior,
                      live_bytes=np.ones((1, E)), n0=1.0, staging_slots=4, reader=_Reader(full),
                      fmt=MXFP4)
    pool.build_tiers()
    pool.fill_layer(0, lambda e: expert_from_full(full, I, e))
    return pool


def _inputs(seed):
    g = torch.Generator().manual_seed(seed)
    xs, ids, ws = [], [], []
    for _ in range(6):
        xs.append((torch.randn(1, H, generator=g) / 4).to(torch.bfloat16))
        ids.append(torch.randperm(E, generator=g)[:TOPK].reshape(1, TOPK))
        ws.append(torch.rand(1, TOPK, generator=g))
    return [(x.cuda(), i.cuda(), w.cuda()) for x, i, w in zip(xs, ids, ws)]


def _check(a, b):
    # same dense W4A16 math; only the GEMV's kNY reduction split can differ (store-shape heuristic)
    if not torch.equal(a, b):
        torch.testing.assert_close(a.float(), b.float(), rtol=1e-2, atol=1e-2)


@cuda_required
def test_pool_matches_static_all_hot_and_after_migration():
    full = _weights()
    ex_pool = _executor(_plan(), full, pool=(pool := _pool(full, (1, 3))))
    ref13 = _executor(_plan(all_hot=(1, 3)), full)
    exact = 0
    for x, ids, w in _inputs(5):
        a = ex_pool.run_layer(0, x, ids, w)
        b = ref13.run_layer(0, x, ids, w)
        exact += int(torch.equal(a, b))
        _check(a, b)
    # migrate to {2, 5}: session routing says so
    d = np.zeros((1, E)); d[0, 2] = d[0, 5] = 100
    job = pool.start_job(d, np.zeros((1, E)), sync=True)
    assert job.error is None and len(job.adds) == 2
    pool.apply_job(job)
    assert {o for o in pool.owner} == {(0, 2), (0, 5)}
    ref25 = _executor(_plan(all_hot=(2, 5)), full)
    for x, ids, w in _inputs(6):
        _check(ex_pool.run_layer(0, x, ids, w), ref25.run_layer(0, x, ids, w))
    print(f"bit-exact {exact}/6 before migration")


@cuda_required
def test_pool_migration_under_cuda_graph_replay():
    full = _weights(seed=4)
    pool = _pool(full, (0, 6))
    ex = _executor(_plan(), full, pool=pool)
    x0, ids0, w0 = _inputs(9)[0]
    sx, sids, sw = x0.clone(), ids0.clone(), w0.clone()
    for _ in range(2):                                   # warm-up (lazy init outside capture)
        ex.run_layer(0, sx, sids, sw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = ex.run_layer(0, sx, sids, sw)
    ref06 = _executor(_plan(all_hot=(0, 6)), full)
    ref37 = _executor(_plan(all_hot=(3, 7)), full)
    for x, ids, w in _inputs(10):
        sx.copy_(x); sids.copy_(ids); sw.copy_(w)
        g.replay(); torch.cuda.synchronize()
        _check(out.clone(), ref06.run_layer(0, x, ids, w))
    d = np.zeros((1, E)); d[0, 3] = d[0, 7] = 100
    pool.apply_job(pool.start_job(d, np.zeros((1, E)), sync=True))
    for x, ids, w in _inputs(11):
        sx.copy_(x); sids.copy_(ids); sw.copy_(w)
        g.replay(); torch.cuda.synchronize()
        _check(out.clone(), ref37.run_layer(0, x, ids, w))


@cuda_required
@pytest.mark.parametrize("m", [4, 40])
def test_prefill_ignores_pool(m):
    """M > 1 (worklist and grouped prefill): the pool is bypassed and the static tiers compute
    every expert — output equals the same plan without a pool."""
    full = _weights(seed=7)
    ex_pool = _executor(_plan(), full, pool=_pool(full, (1, 4)))
    ex_ref = _executor(_plan(), full)
    g = torch.Generator().manual_seed(m)
    x = (torch.randn(m, H, generator=g) / 4).to(torch.bfloat16).cuda()
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)]).cuda()
    w = torch.rand(m, TOPK, generator=g).cuda()
    assert torch.equal(ex_pool.run_layer(0, x, ids, w), ex_ref.run_layer(0, x, ids, w))
