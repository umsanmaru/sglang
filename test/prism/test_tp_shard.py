"""MoE-TP shard (SGLANG_PRISM_TP_SHARD) — expert를 intermediate 축으로 rank에 나눈다.

핵심 성질: rank마다 자른 weight로 계산한 출력의 **합**이 자르지 않은 계산과 같다. 이것이
깨지면 all-reduce 뒤의 값이 조용히 틀린다. 여기서는 CPU에서 그 성질과 plan·calib 변환을 본다.
GPU 2장이 필요한 e2e(로더 hook, kt pool의 node 배치, 실제 PCIe 분산)는 H100 박스 몫이다.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from mxfp4_ref import dequant_ckpt, random_expert_ckpt  # noqa: E402

from sglang.srt.layers.moe.prism import tp_shard as T  # noqa: E402
from sglang.srt.layers.moe.prism.calib import CalibTables  # noqa: E402
from sglang.srt.layers.moe.prism.formats import BF16, MXFP4, FullWeights  # noqa: E402
from sglang.srt.layers.moe.prism.plan import (  # noqa: E402
    PlanError,
    Proj,
    Tier,
    parse_plan,
    validate_static,
)
from sglang.srt.layers.moe.prism.weights import prepare_layer_weights  # noqa: E402

H, I, E, L = 256, 128, 4, 1
BLOCK = 32


def _plan(down_bands, gate_bands=None, kernels=None):
    gate_bands = gate_bands or [[0, 64, "warm"], [64, 256, "cold"]]

    def entry(bands, n):
        cold = any(t == "cold" for _, _, t in bands)
        return {"bands": bands, "cold_shards": [[0, 0, n // 2], [1, n // 2, n]] if cold else []}

    raw = {
        "schema_version": 1, "model_id": "test/tp-shard",
        "dims": {"hidden_size": H, "intermediate_size": I, "num_layers": L,
                 "num_experts": E, "top_k": 2, "dtype": "bfloat16"},
        "kernels": kernels or {"gpu_warm": "torch_bmm", "cpu_cold": "kt_amx_bf16"},
        "default": {"gate": entry(gate_bands, I), "up": entry(gate_bands, I),
                    "down": entry(down_bands, H)},
    }
    plan = parse_plan(raw)
    validate_static(plan)
    return plan


def _moe(gate, up, down, x):
    """참조 계산 (fp64): Σ_e down_e · (silu(gate_e x) ⊙ up_e x). [E,N,K] 텐서들."""
    out = torch.zeros(down.shape[1], dtype=torch.float64)
    for e in range(gate.shape[0]):
        g, u = gate[e].double() @ x, up[e].double() @ x
        out += down[e].double() @ (torch.nn.functional.silu(g) * u)
    return out


# ── 행 집합 ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("size", [1, 2, 4])
def test_local_rows_partition(size):
    rows = [T.local_rows(I, r, size, BLOCK) for r in range(size)]
    assert all(r.numel() == I // size for r in rows)
    assert torch.equal(torch.cat(rows).sort().values, torch.arange(I))
    # 블록 교차: rank r의 첫 블록은 r번 블록이다
    assert [int(r[0]) for r in rows] == [r * BLOCK for r in range(size)]


def test_local_rows_rejects_bad_geometry():
    with pytest.raises(PlanError):
        T.local_rows(I, 0, 3, BLOCK)       # 128 / (32·3) 나눠지지 않음
    with pytest.raises(PlanError):
        T.local_rows(I, 0, 2, 0)           # 포맷 미지원


# ── plan 변환 ────────────────────────────────────────────────────────────────
def test_shard_plan_down_bands_and_shards():
    # 블록 0·1·2 cold, 블록 3 warm → rank 0은 블록 0·2(전부 cold), rank 1은 블록 1(cold)·3(warm)
    plan = _plan([[0, 96, "cold"], [96, 128, "warm"]])
    p0, p1 = (T.shard_plan(plan, r, 2, BLOCK) for r in range(2))
    for p in (p0, p1):
        validate_static(p)
        assert p.dims.intermediate_size == I // 2 and p.dims.hidden_size == H
        ep = p.expert(0, 0)
        # gate/up 밴드(K=hidden)는 그대로, cold shard는 node 한 칸
        assert [(b.start, b.end, b.tier) for b in ep.gate.bands] == [(0, 64, Tier.WARM), (64, 256, Tier.COLD)]
        assert [(s.node, s.n_start, s.n_end) for s in ep.gate.cold_shards] == [(0, 0, I // 2)]
        assert [(s.node, s.n_start, s.n_end) for s in ep.down.cold_shards] == [(0, 0, H)]
    assert [(b.start, b.end, b.tier) for b in p0.expert(0, 0).down.bands] == [(0, 64, Tier.COLD)]
    assert [(b.start, b.end, b.tier) for b in p1.expert(0, 0).down.bands] == [
        (0, 32, Tier.COLD), (32, 64, Tier.WARM)]


def test_shard_plan_drops_cold_shards_when_rank_has_no_cold():
    plan = _plan([[0, 32, "warm"], [32, 64, "cold"], [64, 96, "warm"], [96, 128, "cold"]])
    p0, p1 = (T.shard_plan(plan, r, 2, BLOCK) for r in range(2))
    validate_static(p0)
    validate_static(p1)
    assert p0.expert(0, 0).down.cold_shards == () and not p0.expert(0, 0).down.has_tier(Tier.COLD)
    assert not p1.expert(0, 0).down.has_tier(Tier.WARM)


def test_shard_plan_rows_per_tier_sum_to_original():
    plan = _plan([[0, 32, "hot"], [32, 96, "cold"], [96, 128, "warm"]])
    shards = [T.shard_plan(plan, r, 2, BLOCK) for r in range(2)]
    for tier in Tier:
        assert sum(s.expert(0, 0).down.rows(tier) for s in shards) == plan.expert(0, 0).down.rows(tier)


def test_shard_plan_rejects_unaligned_band():
    plan = _plan([[0, 48, "cold"], [48, 128, "warm"]])
    with pytest.raises(PlanError):
        T.shard_plan(plan, 0, 2, BLOCK)


def test_shard_plan_keeps_shared_expert_objects_shared():
    plan = _plan([[0, 96, "cold"], [96, 128, "warm"]])
    p = T.shard_plan(plan, 1, 2, BLOCK)
    assert len({id(v) for v in p.experts.values()}) == 1   # default 공유가 유지된다 (검증 1회)


# ── weight 자르기: rank 합 = 전체 ────────────────────────────────────────────
@pytest.mark.parametrize("size", [2, 4])
def test_bf16_rank_sum_equals_full(size):
    g = torch.Generator().manual_seed(0)
    w13 = torch.randn(E, 2 * I, H, generator=g).to(torch.bfloat16)
    w2 = torch.randn(E, H, I, generator=g).to(torch.bfloat16)
    x = torch.randn(H, generator=g, dtype=torch.float64)
    ref = _moe(w13[:, :I], w13[:, I:], w2, x)
    total = torch.zeros_like(ref)
    for r in range(size):
        f = BF16.tp_shard(FullWeights(w13=w13, w2=w2), I, r, size)
        i2 = I // size
        assert tuple(f.w13.shape) == (E, 2 * i2, H) and tuple(f.w2.shape) == (E, H, i2)
        total += _moe(f.w13[:, :i2], f.w13[:, i2:], f.w2, x)
    assert torch.allclose(total, ref, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("size", [2, 4])
def test_mxfp4_rank_sum_equals_full(size):
    g = torch.Generator().manual_seed(1)
    c13, s13, c2, s2 = [], [], [], []
    for _ in range(E):
        c, s = random_expert_ckpt(2 * I, H, g)
        c13.append(c.view(torch.uint8)), s13.append(s)
        c, s = random_expert_ckpt(H, I, g)
        c2.append(c.view(torch.uint8)), s2.append(s)
    full = FullWeights(w13=torch.stack(c13), w2=torch.stack(c2),
                       w13_scale=torch.stack(s13), w2_scale=torch.stack(s2))
    x = torch.randn(H, generator=g, dtype=torch.float64)

    def deq(f, inter):
        w13 = torch.stack([dequant_ckpt(f.w13[e], f.w13_scale[e]) for e in range(E)])
        w2 = torch.stack([dequant_ckpt(f.w2[e], f.w2_scale[e]) for e in range(E)])
        return w13[:, :inter], w13[:, inter:], w2

    ref = _moe(*deq(full, I), x)
    total = torch.zeros_like(ref)
    for r in range(size):
        f = MXFP4.tp_shard(full, I, r, size)
        i2 = I // size
        assert tuple(f.w13.shape) == (E, 2 * i2, H // 2) and tuple(f.w2.shape) == (E, H, i2 // 2)
        assert tuple(f.w13_scale.shape) == (E, 2 * i2, H // 32)
        assert tuple(f.w2_scale.shape) == (E, H, i2 // 32)
        MXFP4.check_full_shapes(f, T.shard_plan(_plan([[0, 128, "warm"]]), r, size, BLOCK).dims, "t")
        total += _moe(*deq(f, i2), x)
    assert torch.allclose(total, ref, rtol=1e-9, atol=1e-9)


def test_fp8_is_rejected():
    from sglang.srt.layers.moe.prism.formats import FP8

    assert FP8.tp_block == 0
    with pytest.raises(NotImplementedError):
        FP8.tp_shard(FullWeights(w13=torch.empty(0), w2=torch.empty(0)), I, 0, 2)


# ── 로더까지: 자른 plan + 자른 weight가 기존 로더를 그대로 통과한다 ───────────
def test_prepared_tiers_reassemble_to_rank_weight():
    plan = _plan([[0, 32, "warm"], [32, 96, "cold"], [96, 128, "warm"]])
    g = torch.Generator().manual_seed(2)
    w13 = torch.randn(E, 2 * I, H, generator=g).to(torch.bfloat16)
    w2 = torch.randn(E, H, I, generator=g).to(torch.bfloat16)
    for r in range(2):
        p = T.shard_plan(plan, r, 2, BLOCK)
        f = BF16.tp_shard(FullWeights(w13=w13, w2=w2), I, r, 2)
        prep = prepare_layer_weights(0, f.w13, f.w2, p, pin_memory=False, fmt=BF16)
        i2 = I // 2
        # down의 warm·cold 행을 인덱스대로 되돌리면 이 rank의 w2다
        rebuilt = torch.zeros(E, H, i2, dtype=torch.bfloat16)
        warm, cold = prep.warm.down, prep.cold.down
        for e in range(E):
            o0, o1 = int(warm.row_off[e]), int(warm.row_off[e + 1])
            rows = warm.k_index[o0:o1].long()
            rebuilt[e][:, rows] = warm.w_flat[o0:o1].t()
            c0, c1 = int(cold.row_off[e]), int(cold.row_off[e + 1])
            kr = int(cold.real_rows[e])
            blk = cold.w_flat[c0 * H: c1 * H].view(H, c1 - c0)
            rebuilt[e][:, cold.k_index[c0: c0 + kr].long()] = blk[:, :kr]
        assert torch.equal(rebuilt, f.w2)
        # 전역 좌표로 되돌리면 원본의 그 행들이다
        assert torch.equal(f.w2, w2.index_select(2, T.local_rows(I, r, 2, BLOCK)))


# ── calib ────────────────────────────────────────────────────────────────────
def test_shard_calib_slices_only_down_tables():
    g = torch.Generator().manual_seed(3)
    ng = 5
    t = {}
    for proj, k in (("gate", H), ("up", H), ("down", I)):
        t[f"thr_{proj}"] = torch.rand(L, E, ng, generator=g)
        t[f"wn_{proj}"] = torch.rand(L, E, k, generator=g)
        t[f"pair_dot_{proj}"] = torch.rand(L, E, k // 2, generator=g)
    calib = CalibTables(t)
    for r in range(2):
        rows = T.local_rows(I, r, 2, BLOCK)
        c = T.shard_calib(calib, I, r, 2, BLOCK)
        assert torch.equal(c._t["wn_down"], t["wn_down"][:, :, rows])
        assert torch.equal(c._t["pair_dot_down"], t["pair_dot_down"][:, :, rows[::2] // 2])
        for name in ("thr_down", "wn_gate", "pair_dot_gate", "wn_up", "thr_gate"):
            assert c._t[name] is calib._t[name]          # 공유 (복사 없음)
        assert c.shapes()["wn_down"] == (L, E, I // 2)


# ── cold node 배정 ───────────────────────────────────────────────────────────
def test_cold_node_follows_gpu_when_gpus_on_distinct_nodes():
    assert [T.cold_node_for_rank(r, 2, 2, [1, 0]) for r in range(2)] == [1, 0]
    assert [T.cold_node_for_rank(r, 2, 2, [0, 1]) for r in range(2)] == [0, 1]


def test_cold_node_falls_back_to_rank_when_gpus_share_a_node():
    assert [T.cold_node_for_rank(r, 2, 2, [0, 0]) for r in range(2)] == [0, 1]
    assert [T.cold_node_for_rank(r, 2, 2, None) for r in range(2)] == [0, 1]


def test_more_ranks_than_nodes_get_distinct_slots():
    # GPU 0,1 → node 0, GPU 4,5 → node 1: 같은 node의 rank는 slot 0, 1
    got = [T.cold_placement_for_rank(r, 4, 2, [0, 0, 1, 1]) for r in range(4)]
    assert got == [(0, 0), (0, 1), (1, 0), (1, 1)]
    got = [T.cold_placement_for_rank(r, 4, 2, [1, 0, 1, 0]) for r in range(4)]
    assert got == [(1, 0), (0, 0), (1, 1), (0, 1)]
    # GPU가 한 node에 몰려 있으면 rank 번호로 고르게 나눈다
    got = [T.cold_placement_for_rank(r, 4, 2, [0, 0, 0, 0]) for r in range(4)]
    assert got == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert len(set(got)) == 4


def test_rank_count_not_multiple_of_nodes_is_rejected():
    with pytest.raises(NotImplementedError):
        T.cold_placement_for_rank(0, 3, 2, None)
