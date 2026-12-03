#!/usr/bin/env python3
"""입력 길이를 바꿔 가며 첫 token까지의 시간(TTFT)과 그 뒤 decode 속도를 잰다.
usage: prefill_timing.py <tag> [max_new_tokens=256] [skip=25] [words...=75 400 1200]"""
import json, sys, time, urllib.request
tag = sys.argv[1]; mx = int(sys.argv[2]) if len(sys.argv) > 2 else 256; skip = int(sys.argv[3]) if len(sys.argv) > 3 else 25
sizes = [int(x) for x in sys.argv[4:]] or [75, 400, 1200]
BASE = ("The history of computing is a story of steadily shrinking machines and steadily growing ambitions. "
        "Early engineers built room sized calculators from relays and vacuum tubes, and each new generation "
        "of hardware made the previous one look slow, fragile and expensive. Software followed the same path, "
        "moving from hand written machine code to compilers, operating systems and networks that connect "
        "billions of devices. ").split()
out = {"tag": tag, "max_new_tokens": mx, "skip": skip, "requests": []}
for w in sizes:
    words = (BASE * (w // len(BASE) + 1))[:w]
    prompt = " ".join(words) + "\n\nSummarize the passage above in two sentences.\n"
    body = json.dumps({"text": prompt, "stream": True,
                       "sampling_params": {"max_new_tokens": mx, "temperature": 0, "ignore_eos": True}}).encode()
    req = urllib.request.Request("http://localhost:30113/generate", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); stamps = []; last = 0; text = ""; pt = None
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:]); now = time.perf_counter() - t0
            c = d["meta_info"]["completion_tokens"]; pt = d["meta_info"]["prompt_tokens"]; text = d["text"]
            stamps += [now] * (c - last); last = c
    rate = (len(stamps) - skip) / (stamps[-1] - stamps[skip - 1])
    out["requests"].append({"prompt_tokens": pt, "t_token_s": [round(x, 4) for x in stamps], "ttft_s": round(stamps[0], 4),
                            "tok_per_s_after_skip": round(rate, 4), "text": text})
    print(f"입력 {pt} token: 첫 token {stamps[0]:.2f}s ({pt/stamps[0]:.0f} token/s로 처리)  "
          f"이후 token {skip+1}~{len(stamps)}: {rate:.3f} tok/s  | 출력: {text[:110]!r}", flush=True)
json.dump(out, open(f"prefill_{tag}.json", "w"))
