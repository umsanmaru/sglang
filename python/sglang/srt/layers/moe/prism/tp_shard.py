"""MoE-TP shard — routed expert를 intermediate 축으로 rank에 나눈다 (opt-in, 2026-12-05).

기존 TP 배치(method.is_tp_owner)는 rank 0이 expert 전부를 갖고 나머지 rank는 0을 낸다. 그러면
warm은 GPU 0의 PCIe link 하나로만 읽히고 hot도 GPU 0의 VRAM에만 들어간다. 이 모듈은 일반 TP가
MLP를 나누는 방식 그대로 expert를 나눈다:

    gate/up  [N=inter, K=hidden]  — 출력 행(N)을 rank별로 나눈다
    down     [N=hidden, K=inter]  — 입력 열(K)을 같은 집합으로 나눈다

활성화는 intermediate 원소별이고 down은 그 축의 합이므로, rank r이 자기 행 집합 R_r만으로
계산한 출력은 전체 출력의 부분합이다. 모델의 post-experts all-reduce가 그것을 더한다 — rank
사이에 중간 결과를 주고받지 않는다. 어떤 expert가 뽑히든 일은 rank마다 정확히 1/size다.

행 집합은 **블록 교차**다: intermediate를 `block`(32)행 블록으로 자르고 블록 번호 % size == rank인
것을 rank가 갖는다. 연속 절반으로 자르지 않는 이유는 down의 티어가 K 밴드라서다 — planner plan은
cold 밴드 뒤에 warm 밴드를 두므로 연속으로 자르면 한 rank가 warm을 몰아 갖는다. 블록 교차면 모든
밴드가 rank마다 같은 비율로 나뉜다.

구현은 **입력을 바꾸는 것**이 전부다. rank마다 (1) intermediate가 1/size인 Plan, (2) 자기 행만
남긴 full weight(formats.StoreFormat.tp_shard), (3) down 테이블을 같은 행으로 자른 calib을 만들어
기존 로더·executor에 넘긴다. 그 아래(티어 스토어, 커널, kt)는 이 모드를 모른다.

sparsity: gate/up의 마스크는 K=hidden 축이고 점수 재료(열 노름)는 전체 행렬의 것 그대로라 rank마다
같은 마스크가 나온다. down의 마스크는 K=inter 페어별 판정이고 threshold 곡선은 자르지 않으므로,
각 페어의 생사는 나누기 전과 같다.

cold의 NUMA shard는 **rank당 한 node**로 다시 쓴다: kt는 worker를 node 안의 core 번호에 고정하므로
(worker_pool.cpp) 두 process가 같은 node에 pool을 만들면 같은 core를 겹쳐 쓴다. rank 수가 node 수보다
많으면 같은 node의 rank들이 서로 다른 core 구간을 쓴다 (cold_placement_for_rank의 slot, kt의
KT_CPU_CORE_OFFSET). rank마다 자리를 주는 것은 조립 지점(method.py)의 몫이고, 여기서는 plan의 shard
테이블을 node 한 칸짜리로 바꾼다.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import torch

from sglang.srt.layers.moe.prism.plan import (
    BandSpec,
    ExpertPlan,
    ExpertProjPlan,
    NumaShard,
    Plan,
    PlanError,
    Tier,
)


def local_rows(inter: int, rank: int, size: int, block: int) -> torch.Tensor:
    """rank가 갖는 intermediate 행 번호 (int64, 오름차순). 길이 inter / size."""
    if block <= 0:
        raise PlanError("TP shard: this store format does not support SGLANG_PRISM_TP_SHARD")
    if inter % (block * size):
        raise PlanError(
            f"TP shard: intermediate {inter} is not a multiple of block {block} x tp size {size}")
    # device를 명시한다: create_weights는 모델 생성의 `with torch.device("cuda")` 안에서 불려
    # 기본 device가 GPU다. 행 번호는 CPU에 있는 calib·full weight를 고르는 데 쓴다.
    blocks = torch.arange(rank, inter // block, size, dtype=torch.int64, device="cpu")
    return (blocks[:, None] * block
            + torch.arange(block, dtype=torch.int64, device="cpu")[None, :]).reshape(-1)


def _shard_k_bands(bands, rank: int, size: int, block: int, where: str) -> tuple:
    """K=inter 축 밴드를 rank의 좌표로 옮긴다. 블록 b(전역)는 rank 좌표의 (b − rank) / size번 블록이다."""
    out: list[BandSpec] = []
    for b in bands:
        if b.start % block or b.end % block:
            raise PlanError(
                f"{where}: band [{b.start}, {b.end}) is not aligned to the TP shard block {block}")
        lo = max(-(-(b.start // block - rank) // size), 0)
        hi = max(-(-(b.end // block - rank) // size), 0)
        if hi <= lo:
            continue
        if out and out[-1].tier is b.tier and out[-1].end == lo * block:
            out[-1] = BandSpec(out[-1].start, hi * block, b.tier)
        else:
            out.append(BandSpec(lo * block, hi * block, b.tier))
    return tuple(out)


def _one_node(pp: ExpertProjPlan, bands: tuple, n: int) -> ExpertProjPlan:
    has_cold = any(b.tier is Tier.COLD for b in bands)
    return replace(pp, bands=bands, cold_shards=(NumaShard(0, 0, n),) if has_cold else ())


def shard_plan(plan: Plan, rank: int, size: int, block: int) -> Plan:
    """rank가 실행할 Plan. dims.intermediate_size가 1/size가 되고 down 밴드가 rank 좌표로 옮겨진다.

    gate/up 밴드(K=hidden)는 그대로다. cold_shards는 세 proj 모두 node 0 한 칸이다 — "0"은 이
    rank의 cold pool에서 0번째 subpool을 뜻하고, 실제 node는 조립 지점이 정한다."""
    if not 0 <= rank < size:
        raise PlanError(f"TP shard: rank {rank} out of range for tp size {size}")
    dims = plan.dims
    inter = dims.intermediate_size
    if inter % (block * size):
        raise PlanError(
            f"TP shard: intermediate {inter} is not a multiple of block {block} x tp size {size}")
    new_dims = replace(dims, intermediate_size=inter // size)
    cache: dict[int, ExpertPlan] = {}
    experts: dict = {}
    for key, ep in plan.experts.items():
        new = cache.get(id(ep))
        if new is None:
            where = f"experts[{key}]"
            new = ExpertPlan(
                gate=_one_node(ep.gate, ep.gate.bands, new_dims.intermediate_size),
                up=_one_node(ep.up, ep.up.bands, new_dims.intermediate_size),
                down=_one_node(
                    ep.down, _shard_k_bands(ep.down.bands, rank, size, block, f"{where}.down"),
                    dims.hidden_size),
            )
            cache[id(ep)] = new
        experts[key] = new
    return replace(plan, dims=new_dims, experts=experts)


def shard_calib(calib, inter: int, rank: int, size: int, block: int):
    """calib의 down 테이블(K=inter 축)을 rank의 행으로 자른 새 CalibTables. 나머지는 공유한다."""
    from sglang.srt.layers.moe.prism.calib import CalibTables
    from sglang.srt.layers.moe.prism.plan import PAIR_GROUP

    if block % PAIR_GROUP:
        raise PlanError(f"TP shard block {block} splits a masking pair")
    rows = local_rows(inter, rank, size, block)
    tables = dict(calib._t)
    tables["wn_down"] = tables["wn_down"].index_select(2, rows).contiguous()
    tables["pair_dot_down"] = (
        tables["pair_dot_down"].index_select(2, rows[::PAIR_GROUP] // PAIR_GROUP).contiguous())
    return CalibTables(tables)


def cold_placement_for_rank(rank: int, size: int, num_nodes: int,
                            gpu_nodes: Optional[list]) -> tuple[int, int]:
    """rank의 cold pool 자리: (NUMA node, 그 node 안의 slot). slot은 같은 node를 쓰는 rank 중 몇 번째인가다.

    kt는 worker를 node 안의 core 번호에 고정한다. 같은 node에 pool을 만드는 rank가 둘 이상이면 각자
    slot × (rank당 thread 수)만큼 시작 core를 밀어야 겹치지 않는다 (kt의 KT_CPU_CORE_OFFSET, 조립 지점은
    method.py). rank 수 ≤ node 수이면 slot은 항상 0이다.

    GPU가 붙은 node를 따른다 — warm과 cold가 GPU 옆에 놓이고 prefill의 cold GPU 읽기가 socket을 건너지
    않는다. node마다 rank가 같은 수(size / num_nodes)일 때만 그렇게 하고, 아니면 rank 번호로 고르게 나눈다."""
    if size <= num_nodes:
        if gpu_nodes is not None and len(gpu_nodes) == size and len(set(gpu_nodes)) == size \
                and all(0 <= n < num_nodes for n in gpu_nodes):
            return int(gpu_nodes[rank]), 0
        return rank, 0
    if size % num_nodes:
        raise NotImplementedError(
            f"SGLANG_PRISM_TP_SHARD: tp size {size} is not a multiple of NUMA nodes {num_nodes}")
    per = size // num_nodes
    if gpu_nodes is not None and len(gpu_nodes) == size and all(0 <= n < num_nodes for n in gpu_nodes) \
            and all(gpu_nodes.count(n) == per for n in range(num_nodes)):
        node = int(gpu_nodes[rank])
        return node, sum(1 for r in range(rank) if gpu_nodes[r] == node)
    return rank // per, rank % per


def cold_node_for_rank(rank: int, size: int, num_nodes: int, gpu_nodes: Optional[list]) -> int:
    """rank의 cold pool이 쓸 NUMA node (cold_placement_for_rank의 node)."""
    return cold_placement_for_rank(rank, size, num_nodes, gpu_nodes)[0]
