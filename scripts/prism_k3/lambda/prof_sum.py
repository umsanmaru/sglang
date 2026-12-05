#!/usr/bin/env python3
"""torch profiler trace 요약: GPU kernel/memcpy 이름별 합, busy vs 전체 구간, gap 분포.
usage: prof_sum.py <trace.json[.gz]> [topN=40]"""
import gzip, json, sys, collections
p = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
d = json.load(gzip.open(p) if p.endswith(".gz") else open(p))
ev = [e for e in d["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
ev.sort(key=lambda e: e["ts"])
streams = collections.Counter((e["pid"], e["tid"]) for e in ev)
print("streams:", streams.most_common(6))
t0, t1 = ev[0]["ts"], max(e["ts"] + e["dur"] for e in ev)
agg = collections.defaultdict(lambda: [0, 0.0])
for e in ev:
    a = agg[(e["cat"], e["name"][:110])]; a[0] += 1; a[1] += e["dur"]
busy = 0.0; end = t0; gaps = []
for e in ev:
    s, f = e["ts"], e["ts"] + e["dur"]
    if s > end: gaps.append(s - end)
    busy += max(0.0, f - max(s, end)); end = max(end, f)
span = t1 - t0
print(f"span {span/1e3:.1f} ms  busy(union) {busy/1e3:.1f} ms  ({busy/span*100:.1f}%)  n={len(ev)}")
gaps.sort(reverse=True)
print("largest gaps (us):", [round(g) for g in gaps[:15]])
for lo, hi in ((0, 10), (10, 100), (100, 1000), (1000, 10**9)):
    g = [x for x in gaps if lo <= x < hi]; print(f"  gaps {lo}-{hi}us: n={len(g)} sum={sum(g)/1e3:.1f} ms")
print(f"{'cat':10} {'count':>7} {'total ms':>9} {'mean us':>8}  name")
for (c, n), (k, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:top]:
    print(f"{c:10} {k:7d} {t/1e3:9.1f} {t/k:8.1f}  {n}")
