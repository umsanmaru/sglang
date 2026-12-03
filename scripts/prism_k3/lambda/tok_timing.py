#!/usr/bin/env python3
"""streaming으로 요청해 token마다 도착 시각을 기록한다.
usage: tok_timing.py <tag> [n_requests=3] [max_new_tokens=256] [skip=25]
출력: tokens_<tag>.json (요청별 token 도착 시각 원자료) + 요약 한 줄씩."""
import json, sys, time, urllib.request
tag = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 256; skip = int(sys.argv[4]) if len(sys.argv) > 4 else 25
out = {"tag": tag, "max_new_tokens": mx, "skip": skip, "prompt": "hello", "requests": []}
for r in range(n):
    body = json.dumps({"text": "hello", "stream": True,
                       "sampling_params": {"max_new_tokens": mx, "temperature": 0, "ignore_eos": True}}).encode()
    req = urllib.request.Request("http://localhost:30113/generate", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); stamps = []; last = 0; text = ""
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:]); now = time.perf_counter() - t0
            c = d["meta_info"]["completion_tokens"]; text = d["text"]
            stamps += [now] * (c - last); last = c       # 한 chunk에 token이 여러 개면 같은 시각을 준다
    rate = (len(stamps) - skip) / (stamps[-1] - stamps[skip - 1])
    out["requests"].append({"t_token_s": [round(x, 4) for x in stamps], "n_tokens": len(stamps),
                            "ttft_s": round(stamps[0], 4), "total_s": round(stamps[-1], 4),
                            "tok_per_s_after_skip": round(rate, 4), "text": text})
    print(f"req {r+1}: tokens {len(stamps)}  첫 token {stamps[0]:.2f}s  전체 {stamps[-1]:.2f}s  "
          f"token {skip+1}~{len(stamps)}: {rate:.3f} tok/s ({1000/rate:.1f} ms/token)", flush=True)
json.dump(out, open(f"tokens_{tag}.json", "w"))
