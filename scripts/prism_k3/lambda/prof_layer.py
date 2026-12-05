#!/usr/bin/env python3
"""decode trace에서 prism expert 구간 분해 (main stream 하나 기준).
warm/hot gemv kernel을 이름 template로 구분하고, 각 gemv 뒤 다음 kernel까지의 gap(= cold sync host node 대기 등)을 모은다.
usage: prof_layer.py <trace.json.gz> <warm_substr> <hot_substr>"""
import gzip, json, sys, collections
p, wsub, hsub = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(gzip.open(p))
ev = [e for e in d["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
main = "all"
ev = sorted(ev, key=lambda e: e["ts"])
nw = sum(1 for e in ev if wsub in e["name"])
# step 경계: 첫 layer의 첫 warm 이전 ... 대신 warm 개수로 step 수 추정 (layer당 2 phase)
steps = nw / (2 * 92)
span = ev[-1]["ts"] + ev[-1]["dur"] - ev[0]["ts"]
cls = collections.defaultdict(float); gap_after = collections.defaultdict(float)
end = ev[0]["ts"]; last = "other"
def C(e):
    n = e["name"]
    return "warm" if wsub in n else "hot" if hsub in n else ("nccl" if "nccl" in n else "memcpy" if e["cat"] != "kernel" else "other")
for e in ev:
    c = C(e); cls[c] += e["dur"]
    if e["ts"] > end: gap_after[last] += e["ts"] - end
    f = e["ts"] + e["dur"]
    if f >= end: end = f; last = c
print(f"main stream tid={main}  kernels={len(ev)}  steps≈{steps:.2f}  span/step {span/steps/1e3:.1f} ms")
for c in sorted(cls, key=lambda c: -cls[c]):
    print(f"  {c:7s} busy {cls[c]/steps/1e3:7.2f} ms/step   gap after {gap_after[c]/steps/1e3:7.2f} ms/step")
print(f"  total busy {sum(cls.values())/steps/1e3:.2f}  total gap {sum(gap_after.values())/steps/1e3:.2f} ms/step")
# step 별 span: 큰 gap(>2ms) 또는 첫 warm 기준으로 잘라서 보기
starts = [i for i, e in enumerate(ev) if wsub in e["name"]][:: 2 * 92]
for a, b in zip(starts, starts[1:]):
    print("  step span", round((ev[b]["ts"] - ev[a]["ts"]) / 1e3, 1), "ms")
