#!/usr/bin/env python3
"""teacher-forced input logprob (prefill 경로, M>1이라 sparsity mask 없음). usage: tf_logprob.py <tag> → tf_<tag>.json"""
import json, sys, urllib.request
tag = sys.argv[1]
texts = [
 "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889. Locally nicknamed \"La dame de fer\" (French for \"Iron Lady\"), it was constructed as the centerpiece of the 1889 World's Fair, and to crown the centennial anniversary of the French Revolution.",
 "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\nfor i in range(10):\n    print(i, fibonacci(i))\n",
 "Photosynthesis is the process by which green plants and certain other organisms transform light energy into chemical energy. During photosynthesis in green plants, light energy is captured and used to convert water, carbon dioxide, and minerals into oxygen and energy-rich organic compounds.",
]
out = []
for t in texts:
    body = json.dumps({"text": t, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                       "return_logprob": True, "logprob_start_len": 0}).encode()
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:30113/generate", data=body,
                                                                  headers={"Content-Type": "application/json"})))
    lp = [x[0] for x in d["meta_info"]["input_token_logprobs"] if x[0] is not None]
    ids = [x[1] for x in d["meta_info"]["input_token_logprobs"]]
    out.append({"text": t, "ids": ids, "logprobs": lp, "nll_mean": -sum(lp) / len(lp)})
    print(f"n={len(ids)} mean NLL {-sum(lp)/len(lp):.4f}", flush=True)
json.dump(out, open(f"tf_{tag}.json", "w"))
