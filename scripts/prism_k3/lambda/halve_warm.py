#!/usr/bin/env python3
"""변환된 Prism plan에서 warm을 (layer, proj)마다 절반으로 줄이고 그만큼을 cold로 돌린다.
usage: halve_warm.py <in.json> <out.json> [keep_frac=0.5]
- 32행 block 단위로 옮긴다 (cold tile 정렬 유지). hot, cold_shards, p, lambda는 그대로.
- (layer, proj)마다 expert를 넘어 누적해서 맞추므로 layer별 warm이 정확히 keep_frac이 된다(±32행).
- 각 warm band의 앞쪽 block부터 cold로 바꾼다 (앞의 cold band와 붙어 band 수가 늘지 않는다).
"""
import json, sys
src, dst = sys.argv[1], sys.argv[2]
keep = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
B = 32
p = json.load(open(src))
debt = {}                      # (layer, proj) -> cold로 옮겨야 할 누적 행 수(실수)
tot = {"hot": 0, "warm": 0, "cold": 0}; tot2 = dict(tot)
for o in p["overrides"]:
    for proj in ("gate", "up", "down"):
        pp = o[proj]; key = (o["layer"], proj); out = []
        for s, e, t in pp["bands"]:
            tot[t] += e - s
            if t == "warm":
                d = debt.get(key, 0.0) + (e - s) * (1.0 - keep)
                mv = min(e - s, int(d // B) * B)
                debt[key] = d - mv
                if mv:
                    out.append([s, s + mv, "cold"])
                if s + mv < e:
                    out.append([s + mv, e, "warm"])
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
p["provenance"]["warm_keep_frac"] = keep
p["provenance"]["derived_from"] = src
p["provenance"]["note"] = "warm rows reduced by hand (not a planner result): the removed warm rows were re-tiered to cold"
json.dump(p, open(dst, "w"), separators=(",", ":"))
print("rows before:", tot); print("rows after :", tot2)
print("warm ratio after/before: %.4f" % (tot2["warm"] / tot["warm"]))
