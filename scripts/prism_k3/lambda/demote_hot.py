#!/usr/bin/env python3
"""변환된 Prism plan에서 hot을 (layer, proj)마다 keep_frac만 남기고 나머지를 warm으로 내린다.
usage: demote_hot.py <in.json> <out.json> [keep_frac=0.78]
- planner 결과가 아니다: GPU에 hot이 안 들어갈 때 손으로 맞추는 용도 (halve_warm.py와 같은 방식).
- 32행 block 단위로 옮긴다. warm, cold, cold_shards, p, lambda는 그대로.
- (layer, proj)마다 expert를 넘어 누적해서 맞추므로 layer별 hot이 정확히 keep_frac이 된다(±32행).
- 각 hot band의 뒤쪽 block부터 warm으로 바꾼다.
"""
import json, sys
src, dst = sys.argv[1], sys.argv[2]
keep = float(sys.argv[3]) if len(sys.argv) > 3 else 0.78
B = 32
p = json.load(open(src))
debt = {}
tot = {"hot": 0, "warm": 0, "cold": 0}; tot2 = dict(tot)
for o in p["overrides"]:
    for proj in ("gate", "up", "down"):
        pp = o[proj]; key = (o["layer"], proj); out = []
        for s, e, t in pp["bands"]:
            tot[t] += e - s
            if t == "hot":
                d = debt.get(key, 0.0) + (e - s) * (1.0 - keep)
                mv = min(e - s, int(d // B) * B)
                debt[key] = d - mv
                if e - mv > s:
                    out.append([s, e - mv, "hot"])
                if mv:
                    out.append([e - mv, e, "warm"])
            else:
                out.append([s, e, t])
        merged = []
        for b in out:
            if merged and merged[-1][2] == b[2] and merged[-1][1] == b[0]:
                merged[-1][1] = b[1]
            else:
                merged.append(list(b))
        for s, e, t in merged:
            tot2[t] += e - s
        pp["bands"] = merged
p["provenance"]["hot_keep_frac"] = keep
p["provenance"]["derived_from"] = src
p["provenance"]["note"] = "hot rows reduced by hand (not a planner result): the removed hot rows were re-tiered to warm"
json.dump(p, open(dst, "w"), separators=(",", ":"))
print("rows before:", tot); print("rows after :", tot2)
print("hot ratio after/before: %.4f" % (tot2["hot"] / tot["hot"]))
