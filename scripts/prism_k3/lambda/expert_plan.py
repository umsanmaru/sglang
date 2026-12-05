#!/usr/bin/env python3
"""expert 단위 plan: 각 (layer, expert)는 통째로 hot이거나 통째로 cold다. warm은 없다.
usage: expert_plan.py <ref.json> <out.json> <hot_gib>
- planner 결과가 아니다. 어느 expert를 hot으로 할지는 ref plan에서 그 expert가 받은 GPU 행 수
  (hot 행 x2 + warm 행)로 순위를 매긴다 — planner가 자주 쓰이는 expert에 행을 더 줬다는 가정.
- hot_gib(전체, 모든 GPU 합)를 넘지 않을 때까지 순위대로 hot으로 채운다. 크기는 ref plan의
  hot 행당 바이트(convert 기준 GiB / 행 수)로 잰다.
- p, lambda, default, sparsity는 ref plan 그대로. cold_shards는 cold expert에만 남긴다.
"""
import json, sys
src, dst, hot_gib = sys.argv[1], sys.argv[2], float(sys.argv[3])
p = json.load(open(src))
dims = p["dims"]; H, I = dims["hidden_size"], dims["intermediate_size"]
rows_per_expert = 2 * H + I                       # gate/up은 H행, down은 I행 (band 축 기준)
BYTES_PER_ROW = 182.06 * 2**30 / 114679328        # exp172gb_v6 변환 결과 (hot 182.06 GiB / hot 행 수)
per_expert = rows_per_expert * BYTES_PER_ROW
score = []
for i, o in enumerate(p["overrides"]):
    s = 0
    for proj in ("gate", "up", "down"):
        for a, b, t in o[proj]["bands"]:
            s += (b - a) * (2 if t == "hot" else 1 if t == "warm" else 0)
    score.append((s, -o["layer"], -o["expert"], i))
score.sort(reverse=True)
n_hot = int(hot_gib * 2**30 // per_expert)
hot_idx = {x[3] for x in score[:n_hot]}
per_layer = {}
for i, o in enumerate(p["overrides"]):
    t = "hot" if i in hot_idx else "cold"
    if t == "hot":
        per_layer[o["layer"]] = per_layer.get(o["layer"], 0) + 1
    for proj in ("gate", "up", "down"):
        n = H if proj != "down" else I
        o[proj]["bands"] = [[0, n, t]]
        if t == "hot":
            o[proj].pop("cold_shards", None)      # cold band이 없으면 cold_shards가 있으면 안 된다
p["provenance"].update({
    "derived_from": src, "expert_granular": True, "hot_gib_target": hot_gib, "n_hot_experts": n_hot,
    "note": "whole-expert hot/cold by hand (not a planner result): experts ranked by GPU rows in the ref plan",
})
json.dump(p, open(dst, "w"), separators=(",", ":"))
print("experts total %d, hot %d (%.2f%%), hot %.2f GiB, cold %.2f GiB" % (
    len(p["overrides"]), n_hot, 100 * n_hot / len(p["overrides"]), n_hot * per_expert / 2**30,
    (len(p["overrides"]) - n_hot) * per_expert / 2**30))
v = sorted(per_layer.get(l, 0) for l in range(1, 93))
print("hot experts per layer: min %d median %d max %d" % (v[0], v[len(v) // 2], v[-1]))
