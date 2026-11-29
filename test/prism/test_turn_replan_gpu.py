"""turn_replan GPU parity + mask coverage (mxfp4 store, kt_tile_k2_mxfp4 cold, k2wl2 sparsity).

A promoted 32-row block must be computed exactly once on every path:
  * decode (M=1, masked): by the delta tier only — its warm (GPU) and cold (kt) static rows are skipped
    through the NaN score rows, at threshold 0 (the dense hash layers' case), a middle threshold, and an
    infinite threshold (every static warm/cold pair dead);
  * prefill (M>1, masks off): by its static tier only (delta tier off) — bit-identical to the base plan;
  * CUDA-graph replay across a migration (in-place buffer updates).
Reference: a static plan whose bands make exactly those blocks hot.  Negative control: the same
re-plan without the poison must NOT match (the rows would be counted twice)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from mxfp4_ref import random_expert_ckpt  # noqa: E402

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
try:
    import kt_kernel  # noqa: F401
    HAS_KT = True
except Exception:  # pragma: no cover
    HAS_KT = False
kt_required = pytest.mark.skipif(not HAS_KT, reason="kt_kernel required")

E, H, I, TOPK, MAX_TOKENS = 8, 512, 512, 2, 64
DIMS = {"hidden_size": H, "intermediate_size": I, "num_layers": 1, "num_experts": E, "top_k": TOPK,
        "dtype": "bfloat16"}
NG, GRID, PMAX, RENORM, P, LAM = 201, 0.005, 0.9, 3, 0.5, 4.0
BASE = [[0, 64, "hot"], [64, 128, "warm"], [128, 512, "cold"]]
PROMOTE = (2, 4)          # block 2 = rows 64..95 (warm), block 4 = rows 128..159 (cold)


def _bands_promoted():
    return [[0, 96, "hot"], [96, 128, "warm"], [128, 160, "hot"], [160, 512, "cold"]]


def _plan(bands, calib_path):
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static

    nn = numa_node_count()
    shards = [[0, 0, 256], [1, 256, 512]] if nn >= 2 else [[0, 0, 512]]
    ent = {"bands": bands, "cold_shards": shards, "p": P, "lambda": LAM}
    raw = {"schema_version": 2, "model_id": "test/tiny-mxfp4-replan", "dims": dict(DIMS),
           "kernels": {"gpu_warm": "gemv_worklist_mxfp4", "cpu_cold": "kt_tile_k2_mxfp4"},
           "default": {"gate": dict(ent), "up": dict(ent), "down": dict(ent)},
           "sparsity": {"score": "k2wl2", "calib": {"path": calib_path, "sha256": "a" * 64},
                        "pmax": PMAX, "grid": GRID, "ng": NG, "renorm_it": RENORM}}
    plan = parse_plan(raw)
    validate_static(plan)
    return plan


def _calib(tmp_path, thr):
    from sglang.srt.layers.moe.prism.calib import CalibTables
    from sglang.srt.layers.moe.prism.plan import CalibRef, SparsitySpec

    g = torch.Generator().manual_seed(5)
    blob = {"wn_g": torch.rand(1, E, H, generator=g) + 0.5, "wn_u": torch.rand(1, E, H, generator=g) + 0.5,
            "wn_d": torch.rand(1, E, I, generator=g) + 0.5,
            "cg": torch.randn(1, E, H // 2, generator=g) * 0.1, "cu": torch.randn(1, E, H // 2, generator=g) * 0.1,
            "cd": torch.randn(1, E, I // 2, generator=g) * 0.1}
    for k in ("tg2l", "tu2l", "td2l"):
        blob[k] = torch.full((1, E, NG), float(thr))
    path = tmp_path / f"calib_{thr:g}.pt"
    torch.save(blob, path)
    spec = SparsitySpec(score="k2wl2", calib=CalibRef(path=str(path), sha256="a" * 64),
                        pmax=PMAX, grid=GRID, ng=NG, renorm_it=RENORM)
    return CalibTables.load(spec, verify_digest=False), str(path)


def _weights(seed=61):
    g = torch.Generator().manual_seed(seed)
    c13, s13, c2, s2 = [], [], [], []
    for _ in range(E):
        c, s = random_expert_ckpt(2 * I, H, g, exact=False); c13.append(c); s13.append(s)
        c, s = random_expert_ckpt(H, I, g, exact=False); c2.append(c); s2.append(s)
    to_f32 = lambda s: torch.ldexp(torch.ones(s.shape), s.int() - 127)
    return dict(w13=torch.stack(c13), w2=torch.stack(c2), w13_scale=to_f32(torch.stack(s13)),
                w2_scale=to_f32(torch.stack(s2)))


def _executor(plan, calib, w):
    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
    from sglang.srt.layers.moe.prism.executor import PrismExecutor
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.resources import ExecutionResources, ResourceSpec
    from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

    prepared = prepare_layer_weights(0, plan=plan, calib=calib, device=torch.device("cuda"), **w)
    cold = KtColdBackend(plan, max_tokens=MAX_TOKENS, num_numa_nodes=numa_node_count(), cpuinfer_threads=4)
    cold.keep_replan_index = True
    cold.load_layer(0, prepared.cold, prepared.thr)
    spec = ResourceSpec.from_plan(plan, max_tokens=MAX_TOKENS, device=torch.device("cuda"))
    ex = PrismExecutor(plan, ExecutionResources(spec), cold)
    ex.register_layer(0, prepared)
    return ex


class _Reader:
    def __init__(self, w):
        self.w = w

    def blocks(self, l, e, p, blks):
        from sglang.srt.layers.moe.prism.checkpoint_reader import expert_rows
        w = self.w
        src = {"gate": (w["w13"][e, :I], w["w13_scale"][e, :I]), "up": (w["w13"][e, I:], w["w13_scale"][e, I:]),
               "down": (w["w2"][e], w["w2_scale"][e])}[p]
        codes, scales = expert_rows(*src)
        b = torch.as_tensor(list(blks))
        return codes.view(-1, 16, codes.shape[1])[b], scales.view(-1, 1, scales.shape[1])[b]


def _asset(tmp_path):
    """One-layer asset; the solver is bypassed (the test sets the target), tiers mirror BASE."""
    nb = 512 // 32
    t = np.full((1, E, nb), 2, np.uint8); t[..., :2] = 0; t[..., 2:4] = 1
    arrs = {}
    for p in ("gate", "up", "down"):
        arrs[f"tier_{p}"] = t
        arrs[f"order_{p}"] = np.tile(np.arange(nb, dtype=np.uint8), (1, E, 1))
        arrs[f"qblk_{p}"] = np.ones((1, E, nb), np.float16)
    path = tmp_path / "asset.npz"
    np.savez(path, lat=np.array([1.0]), pers=np.array([1.0]), reg=np.array([0], np.int32), hh=np.array([0], np.int32),
             hw=np.array([0], np.int32), r_layer=np.array([0], np.int16), r_expert=np.array([0], np.int16),
             r_proj=np.array([0], np.int8), f_old=np.full((1, E), TOPK / E), budget=np.array(1e9),
             pinned=np.array(0.0), **arrs)
    return str(path)


def _replanner(tmp_path, ex, w):
    from sglang.srt.layers.moe.prism.formats import MXFP4
    from sglang.srt.layers.moe.prism.turn_replan import TurnReplanner

    rp = TurnReplanner(_asset(tmp_path), None, "cuda", budget_bytes=64 * 3 * (16 * 512 + 512), num_layers=1,
                       num_experts=E, top_k=TOPK, hidden=H, inter=I, fmt=MXFP4)
    rp.reader = _Reader(w)
    rp.register_layer(0, ex._tiers[0], ex._cold)
    ex._replan = rp
    rp._initialized = True
    return rp


def _migrate(rp, target_blocks):
    from sglang.srt.layers.moe.prism.turn_replan import Job

    job = Job(seq=rp._seq + 1, t_start=0.0)
    rp._seq += 1
    for p in ("gate", "up", "down"):
        tgt = sorted((e, b) for e in range(E) for b in target_blocks)
        old = set(rp.arenas[0][p].content)
        job.target[(0, p)] = tgt
        job.removes[(0, p)] = sorted(old - set(tgt))
        adds = sorted(set(tgt) - old)
        job.adds[(0, p)] = [(e, b, j) for j, (e, b) in enumerate(adds)]
        if adds:
            c, s = zip(*(rp.reader.blocks(0, e, p, [b]) for e, b in adds))
            job.staged[p] = (torch.cat(c).pin_memory(), torch.cat(s).pin_memory())
        else:
            job.staged[p] = (torch.empty(1, 16, rp.N[p], dtype=torch.uint8).pin_memory(),
                             torch.empty(1, 1, rp.N[p], dtype=torch.uint8).pin_memory())
    rp.apply_job(job)


def _inputs(m, seed):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(m, H, generator=g) / 4).to(torch.bfloat16)
    w = torch.rand(m, TOPK, generator=g)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)])
    return x.cuda(), ids.cuda(), w.cuda()


def _close(a, b, tol=1e-2):
    # bf16 wire: every tier partial is rounded to bf16 before the fp32 rejoin, so a different split of
    # the same rows moves outputs by ~1 ulp of the partials' scale; compare relative to the output scale.
    err = (a.float() - b.float()).abs().max().item() / (b.float().abs().max().item() + 1e-6)
    assert err < tol, f"max|a-b|/max|b| = {err:.3e}"
    return err


@cuda_required
@kt_required
@pytest.mark.parametrize("thr", [0.0, 0.05, 1e9])
def test_promoted_rows_computed_once_decode_and_prefill(tmp_path, thr, monkeypatch):
    w = _weights()
    calib, cpath = _calib(tmp_path, thr)
    ex = _executor(_plan(BASE, cpath), calib, w)
    ref = _executor(_plan(_bands_promoted(), cpath), calib, w)
    base = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    _migrate(rp, PROMOTE)
    n_nan = sum(int(torch.isnan(t).sum()) for h in [rp.handles[0]] for t in list(h.warm_spec_a.values()) + list(h.cold_table.values()) if t is not None)
    assert n_nan == 3 * E * 2 * 32                       # 3 projs x E experts x (1 warm + 1 cold block) x 32 rows
    worst = 0.0
    for s in range(6):
        x, ids, wt = _inputs(1, 100 + s)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = ref.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        _close(a, b)
        worst = max(worst, (a.float() - b.float()).abs().max().item())
    for m in (3, 40):                                    # prefill: delta tier off, static tiers compute everything
        x, ids, wt = _inputs(m, 200 + m)
        a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        c = base.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        b = ref.run_layer(0, x, ids, wt, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert torch.equal(a, c), "prefill must not see the re-plan"
        _close(a, b)
    print(f"thr={thr}: decode max|replan-static| {worst:.3e}")


@cuda_required
@kt_required
def test_negative_control_without_poison_double_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_DEBUG_NOPOISON", "1")
    w = _weights()
    calib, cpath = _calib(tmp_path, 0.0)
    ex = _executor(_plan(BASE, cpath), calib, w)
    ref = _executor(_plan(_bands_promoted(), cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    _migrate(rp, PROMOTE)
    x, ids, wt = _inputs(1, 7)
    a = ex.run_layer(0, x, ids, wt, swiglu_limit=10.0)
    b = ref.run_layer(0, x, ids, wt, swiglu_limit=10.0)
    torch.cuda.synchronize()
    with pytest.raises(AssertionError):
        _close(a, b)


@cuda_required
@kt_required
def test_migration_under_cuda_graph_replay(tmp_path):
    from sglang.srt.layers.moe.prism.executor import PrismExecutor  # noqa: F401

    w = _weights(seed=4)
    calib, cpath = _calib(tmp_path, 0.05)
    ex = _executor(_plan(BASE, cpath), calib, w)
    rp = _replanner(tmp_path, ex, w)
    _migrate(rp, (2,))
    x0, ids0, w0 = _inputs(1, 9)
    sx, sids, sw = x0.clone(), ids0.clone(), w0.clone()
    ex._force_graph_path = True
    for _ in range(2):
        ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = ex.run_layer(0, sx, sids, sw, swiglu_limit=10.0)
    ref2 = _executor(_plan([[0, 96, "hot"], [96, 128, "warm"], [128, 512, "cold"]], cpath), calib, w)
    for s in range(3):
        x, ids, wt = _inputs(1, 20 + s)
        sx.copy_(x); sids.copy_(ids); sw.copy_(wt)
        g.replay(); torch.cuda.synchronize()
        _close(out.clone(), ref2.run_layer(0, x, ids, wt, swiglu_limit=10.0))
    _migrate(rp, (4,))                                     # warm block back, cold block 4 promoted
    ref4 = _executor(_plan([[0, 64, "hot"], [64, 128, "warm"], [128, 160, "hot"], [160, 512, "cold"]], cpath), calib, w)
    for s in range(3):
        x, ids, wt = _inputs(1, 30 + s)
        sx.copy_(x); sids.copy_(ids); sw.copy_(wt)
        g.replay(); torch.cuda.synchronize()
        _close(out.clone(), ref4.run_layer(0, x, ids, wt, swiglu_limit=10.0))
