#!/usr/bin/env python3
"""trace에서 직접 다시 계산 (4절): tps_skip = (n-1-25)/(t[n-1]-t[25]), decode time = t[n-1]-t[0]. usage: recompute.py <results/lane>"""
import glob, json, sys, statistics as st
rows = []
for ds in ("aime26", "gpqa", "swebench"):
    fs = sorted(glob.glob(f"{sys.argv[1]}/{ds}/*.trace.jsonl"))
    if not fs: continue
    for line in open(fs[-1]):
        r = json.loads(line)
        t = r.get("token_times") or r.get("t_tokens") or r.get("token_times_s")
        if t is None:
            print("keys:", sorted(r.keys())); sys.exit(1)
        n = len(t); u = r.get("usage") or {}
        rows.append((ds, (r.get("prompt_ref") or {}).get("row_id"), n, (n - 1 - 25) / (t[-1] - t[25]), t[-1] - t[0],
                     (n - 1) / (t[-1] - t[0]), r.get("finish_reason"), u.get("completion_tokens"), u.get("prompt_tokens"),
                     r.get("token_times_source"), r.get("token_count_mismatch")))
for x in rows: print("%-8s %-22s n=%d tps_skip %.3f decode %.2fs all %.3f %s ct=%s pt=%s src=%s mism=%s" % x)
print("mean tps_skip %.3f  decode %.3f s  all-token %.3f" % (st.mean(x[3] for x in rows), st.mean(x[4] for x in rows), st.mean(x[5] for x in rows)))
for ds in ("aime26", "gpqa", "swebench"):
    v = [x[3] for x in rows if x[0] == ds]
    if v: print(f"  {ds}: tps_skip mean {st.mean(v):.3f}")
