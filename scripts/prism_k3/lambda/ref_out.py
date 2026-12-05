#!/usr/bin/env python3
"""기준 출력 저장: prompt 3개, temperature 0, 128 token. usage: ref_out.py <tag>  → out_<tag>.json"""
import json, sys, urllib.request
tag = sys.argv[1]
prompts = ["What is the capital of France? Answer in one sentence.",
           "Compute 17 × 23. Give only the number.",
           "프랑스의 수도는 어디인가요?"]
res = []
for p in prompts:
    body = json.dumps({"model": "k3", "messages": [{"role": "user", "content": p}],
                       "temperature": 0, "max_tokens": 128}).encode()
    req = urllib.request.Request("http://localhost:30113/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req))
    txt = d["choices"][0]["message"]["content"]
    res.append({"prompt": p, "text": txt, "usage": d.get("usage")})
    print("=" * 20, p, "\n", txt, flush=True)
# raw token id 비교용: /generate (hello, 64 token, ids 포함)
body = json.dumps({"text": "hello", "sampling_params": {"max_new_tokens": 64, "temperature": 0, "ignore_eos": True},
                   "return_logprob": True, "top_logprobs_num": 0}).encode()
d = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:30113/generate", data=body,
                                                              headers={"Content-Type": "application/json"})))
ids = [t[1] for t in d["meta_info"]["output_token_logprobs"]]
res.append({"prompt": "hello(raw)", "text": d["text"], "ids": ids,
            "logprobs": [t[0] for t in d["meta_info"]["output_token_logprobs"]]})
json.dump(res, open(f"out_{tag}.json", "w"), ensure_ascii=False, indent=1)
