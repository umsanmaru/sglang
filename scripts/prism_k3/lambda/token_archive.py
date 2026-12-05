#!/usr/bin/env python3
"""측정 pass의 trace + 같은 요청의 non-stream 재실행(return_token_ids)으로 token별 기록을 만든다.
usage: token_archive.py <results/lane> <out_prefix>
출력: <out_prefix>.json (요청별 전체), <out_prefix>.csv (token별 한 줄)"""
import csv, glob, hashlib, json, sys, urllib.request
lane_dir, outp = sys.argv[1], sys.argv[2]
URL = "http://127.0.0.1:30113/v1/chat/completions"
reqs = []
for ds in ("aime26", "gpqa", "swebench"):
    f = sorted(glob.glob(f"{lane_dir}/{ds}/*.trace.jsonl"))[-1]
    for line in open(f):
        r = json.loads(line)
        # 측정 pass에서 token마다의 text 조각: usage token 수가 늘어난 chunk의 delta
        pieces = []
        for ch in r["chunks"]:
            d = ch.get("delta") if isinstance(ch, dict) else None
            pieces.append(ch)
        body = {"model": "k3", "messages": r["request_messages"], "max_tokens": 256, "temperature": 0.0,
                "ignore_eos": True, "stream": False, "return_token_ids": True}
        d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
                                                                      headers={"Content-Type": "application/json"}), timeout=1800))
        ch0 = d["choices"][0]
        ids = ch0.get("response_token_ids") or ch0.get("token_ids"); pids = ch0.get("prompt_token_ids")
        text_rerun = (ch0["message"].get("reasoning_content") or "") + (ch0["message"].get("content") or "")
        text_meas = (r.get("reasoning") or "") + (r.get("content") or "")
        t = r["token_times"]
        gaps = [None] + [round((t[i] - t[i - 1]) * 1000, 3) for i in range(1, len(t))]
        reqs.append({"dataset": ds, "row_id": r["prompt_ref"].get("row_id"), "prompt_sha256": r["request_messages_sha256"],
                     "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                     "finish_reason": r["finish_reason"], "token_times_source": r["token_times_source"],
                     "t_send_unix": r["t_send_unix"], "t_first_chunk_s": r["t_first_chunk_s"],
                     "token_times_s": t, "inter_token_gap_ms": gaps,
                     "output_token_ids_rerun": ids, "prompt_token_ids_rerun": pids,
                     "text_measured": text_meas, "text_rerun_matches_measured": text_rerun == text_meas,
                     "text_rerun": None if text_rerun == text_meas else text_rerun,
                     "chunks_measured": r["chunks"]})
        print(ds, r["prompt_ref"].get("row_id"), "ids", None if ids is None else len(ids), "text match", text_rerun == text_meas, flush=True)
json.dump({"lane": lane_dir, "note": "token_times/gaps는 측정 pass(stream, continuous_usage_stats). token id는 같은 서버에 같은 요청을 "
           "non-stream + return_token_ids로 다시 보내 얻었다 (temperature 0). text_rerun_matches_measured가 True인 요청만 id와 시각이 같은 token이다.",
           "requests": reqs}, open(outp + ".json", "w"), ensure_ascii=False)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/ubuntu/k3/ckpt/Kimi-K3", trust_remote_code=True)
except Exception as e:
    tok = None; print("tokenizer unavailable:", e)
with open(outp + ".csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["dataset", "row_id", "idx", "token_id", "token_text", "t_s", "gap_ms", "ids_match_measured_text"])
    for q in reqs:
        ids = q["output_token_ids_rerun"] or []
        for i, ts in enumerate(q["token_times_s"]):
            tid = ids[i] if i < len(ids) else None
            txt = tok.decode([tid]) if (tok is not None and tid is not None) else ""
            w.writerow([q["dataset"], q["row_id"], i, tid, txt, ts, q["inter_token_gap_ms"][i], q["text_rerun_matches_measured"]])
print("wrote", outp + ".json", outp + ".csv")
