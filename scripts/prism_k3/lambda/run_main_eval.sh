#!/bin/bash
# decode main eval (kimi_decode_eval_settings.md 1~5절) — Lambda용. usage: run_main_eval.sh <lane> <smoke|measure|all>
set -uo pipefail
cd ~/k3/prism-eval; source ~/miniconda3/etc/profile.d/conda.sh; conda activate prism-k3
LANE=$1; WHAT=${2:-all}; URL=http://127.0.0.1:${PORT:-30113}; STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=results/$LANE; mkdir -p $OUT/conditions runs/logs
COMMON=(--config configs/grid.yaml --engines "$LANE" --concurrency 1 --warmup 0 --save-records --no-progress --trace
        --skip-decode-tokens 25 --extra-body-json '{"stream_options":{"continuous_usage_stats":true}}')
cond() {  # 상태 기록: host/node 메모리, THP, interrupt 총계
  { date -u +%s; free -m | sed -n 2p; for n in 0 1; do grep -E "MemFree|FilePages" /sys/devices/system/node/node$n/meminfo; done
    grep -E "thp_fault_fallback |thp_fault_alloc " /proc/vmstat; grep -E "^intr" /proc/stat | cut -d" " -f1-2
    cat /sys/kernel/mm/transparent_hugepage/enabled; nvidia-smi --query-gpu=index,memory.used,temperature.gpu,clocks.sm --format=csv,noheader -i 0,4; } > $OUT/conditions/$1_$STAMP.txt
}
warmup() {
  for i in 1 2 3; do curl -s $URL/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"k3","messages":[{"role":"user","content":"Count from one to twenty in words, then stop."}],"max_tokens":64,"temperature":0}' >/dev/null; done
  LONG=$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog while the committee reviews the quarterly report on regional water usage.']*35))")
  for i in 1 2; do curl -s $URL/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"k3\",\"messages\":[{\"role\":\"user\",\"content\":\"$LONG Summarize.\"}],\"max_tokens\":64,\"temperature\":0}" | python3 -c "import sys,json; u=json.load(sys.stdin)['usage']; print('warmup long prompt_tokens', u['prompt_tokens'])"; done
}
sampler_start() { ( prev=$(awk '/^intr/{print $2}' /proc/stat); while true; do sleep 2; cur=$(awk '/^intr/{print $2}' /proc/stat); echo "$(date +%s.%N) $(( (cur-prev)/2 )) $(awk '/MemFree/{print $4}' /sys/devices/system/node/node0/meminfo) $(awk '/MemFree/{print $4}' /sys/devices/system/node/node1/meminfo)"; prev=$cur; done ) > $OUT/conditions/intr_$1_$STAMP.log & SPID=$!; }
DS=("aime26 datasets/aime26.jsonl prompt" "gpqa datasets/gpqa.jsonl prompt" "swebench datasets/swebench3.jsonl problem_statement")
if [ "$WHAT" = smoke ] || [ "$WHAT" = all ]; then
  warmup; cond smoke_before
  for d in "${DS[@]}"; do set -- $d
    python -u -m prism_eval run "${COMMON[@]}" --out-dir $OUT/smoke_$STAMP/$1 --workload dataset --dataset $2 --prompt-field $3 \
      --dataset-key $1 --dataset-limit 1 --output-len 48 --timeout 1800 2>&1 | tail -3
  done
  python3 - $OUT/smoke_$STAMP <<'PY' | tee $OUT/SMOKE_$STAMP.txt
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/**/*.trace.jsonl", recursive=True)):
    for line in open(f):
        r = json.loads(line); ref = r.get("prompt_ref") or {}
        print("---", ref.get("dataset"), ref.get("row_id"), r.get("finish_reason"), (r.get("usage") or {}).get("completion_tokens"))
        print((r.get("reasoning") or "") + (r.get("content") or ""))
PY
fi
if [ "$WHAT" = measure ] || [ "$WHAT" = all ]; then
  cond measure_before; sampler_start measure
  for d in "${DS[@]}"; do set -- $d
    python -u -m prism_eval run "${COMMON[@]}" --out-dir $OUT/$1 --workload dataset --dataset $2 --prompt-field $3 \
      --dataset-key $1 --output-len 256 --reps 1 --timeout 1800 2>&1 | tee runs/logs/$LANE.$1.$STAMP.log | tail -4
  done
  kill $SPID; cond measure_after
fi
echo DONE $STAMP
