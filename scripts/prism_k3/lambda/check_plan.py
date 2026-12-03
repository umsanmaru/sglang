#!/usr/bin/env python
"""변환된 prism plan의 사전 검사 (모델 로딩 전). 읽기만 한다."""
import sys, json, time, collections, hashlib
import numpy as np
sys.path.insert(0, "sglang-k3/python")
from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static, Proj, Tier
from sglang.srt.layers.moe.prism.calib import CalibTables
from sglang.srt.layers.moe.prism.index import from_bands, validate_layer
path = sys.argv[1]
t0 = time.time()
print("plan sha256:", hashlib.sha256(open(path, "rb").read()).hexdigest())
raw = json.load(open(path))
plan = parse_plan(raw)
print(f"parse_plan OK ({time.time()-t0:.0f}s) model_id={plan.model_id} dims={plan.dims} kernels={plan.kernels}")
print("sparsity:", plan.sparsity)
calib = CalibTables.load(plan.sparsity)       # sha256 대조 포함
calib.check_dims(plan.dims, plan.sparsity)
validate_static(plan, calib_probe=calib.probe())
print(f"validate_static (calib probe 포함) OK ({time.time()-t0:.0f}s)")
d = plan.dims; BPE = 0.5 + 1/32; G = 2**30
L, E = d.num_layers, d.num_experts
tiers = (Tier.HOT, Tier.WARM, Tier.COLD)
rows = np.zeros((L, 3, 3), dtype=np.int64)          # layer, proj, tier : K rows (sum over experts)
has = np.zeros((L, 3, 3, E), dtype=bool)
order = collections.Counter(); nb = collections.Counter()
budget = collections.Counter(); shards = collections.Counter()
for l in range(1, L):
    for e in range(E):
        ep = plan.expert(l, e)
        for pi, proj in enumerate(Proj):
            pp = ep.proj(proj)
            seq = []
            for b in pp.bands:
                ti = tiers.index(b.tier)
                rows[l, pi, ti] += b.end - b.start
                has[l, pi, ti, e] = True
                if not seq or seq[-1] != b.tier.value[0].upper(): seq.append(b.tier.value[0].upper())
            # 연속 중복 제거한 티어 순서 (밴드가 잘게 섞이면 길어진다) → 처음 등장 순서만 요약
            first = "".join(dict.fromkeys(seq))
            order[(proj.value, first, "contig" if len(seq) == len(first) else "interleaved")] += 1
            nb[len(pp.bands)] += 1
            budget[(l, proj.value, pp.sparsity_p, pp.sparsity_lambda)] += 1
            shards[(l, proj.value, pp.cold_shards)] += 1
N = {0: d.intermediate_size, 1: d.intermediate_size, 2: d.hidden_size}
gib = np.zeros((L, 3))
for pi in range(3): gib += rows[:, pi, :] * N[pi] * BPE / G
tot = gib.sum(0)
print(f"TOTAL  hot {tot[0]:.2f} GiB  warm {tot[1]:.2f} GiB  cold {tot[2]:.2f} GiB  sum {tot.sum():.2f}")
print("per-layer hot GiB : min %.3f max %.3f (layer %d); layers with hot: %d" % (gib[1:,0].min(), gib[1:,0].max(), 1+gib[1:,0].argmax(), (gib[1:,0]>0).sum()))
print("per-layer warm GiB: min %.2f max %.2f (layer %d)" % (gib[1:,1].min(), gib[1:,1].max(), 1+gib[1:,1].argmax()))
print("per-layer cold GiB: min %.2f max %.2f" % (gib[1:,2].min(), gib[1:,2].max()))
print("hot GiB by layer (nonzero):", {int(l): round(float(gib[l,0]),3) for l in range(1,L) if gib[l,0] > 0})
kr = rows.sum(axis=(0,1))   # K rows per tier (모든 layer·proj·expert 합)
for ti, t in enumerate(("hot","warm","cold")):
    print(f"K-rows {t}: {int(kr[ti]):,}  -> GPU 메타(idx u16 + a f32 + c f32/2 = 8B/row) {kr[ti]*8/G:.2f} GiB")
# cold backend 제약
bad = []
for l in range(1, L):
    for pi, proj in enumerate(Proj):
        if not has[l, pi, 2].any(): bad.append(f"L{l} {proj.value}: cold 행 없음")
        elif not has[l, pi, 2, 0]: bad.append(f"L{l} {proj.value}: expert 0에 cold 없음 (다른 expert {int(has[l,pi,2].sum())}개엔 있음)")
print("cold 존재 검사 위반:", len(bad), bad[:10])
gu = sum(int((has[l,0,2] != has[l,1,2]).sum()) for l in range(1, L))
print("gate/up cold 유무가 엇갈린 expert 수:", gu)
nb_l = collections.Counter((l, p) for (l, p, _, _) in budget)
print("layer×proj 안에서 (p, lambda)가 둘 이상인 경우:", sum(1 for v in nb_l.values() if v > 1), "| 값:", sorted({(p, lam) for (_, _, p, lam) in budget}))
sh_l = collections.Counter((l, p) for (l, p, s) in shards if s)
print("layer×proj 안에서 cold_shards(비어있지 않은 것)가 둘 이상인 경우:", sum(1 for v in sh_l.values() if v > 1))
print("cold_shards 종류:", sorted({(p, tuple((s.node, s.n_start, s.n_end) for s in sh)) for (_, p, sh) in shards}))
print("no-cold expert×proj 수 (cold_shards 빈 것):", sum(v for (l, p, s), v in shards.items() if not s))
print("티어 순서 (proj, 첫 등장 순서, 연속/교차) 상위:")
for k, v in order.most_common(24): print("   ", v, k)
print("region당 band 수 분포: min %d max %d mean %.1f" % (min(nb), max(nb), sum(k*v for k, v in nb.items())/sum(nb.values())))
t1 = time.time()
for l in (1, 46, 92):
    validate_layer(from_bands(plan, l), d, l)
print(f"runtime index.from_bands + validate_layer OK on layers 1, 46, 92 ({time.time()-t1:.0f}s)")
print(f"done {time.time()-t0:.0f}s")
