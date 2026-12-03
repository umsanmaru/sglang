#!/bin/bash
# usage: run_real.sh <plan.json> <tag>     실제 checkpoint 로딩. MEM_FRAC 기본 0.90.
cd ~/k3; source ~/miniconda3/etc/profile.d/conda.sh; conda activate prism-k3
K3=sglang-k3/scripts/prism_k3
CKPT=$HOME/k3/ckpt/Kimi-K3
PLAN=$1; TAG=$2
date +%s > start_$TAG
# host 메모리(used, buff/cache, available MiB) / GPU 0,1 메모리(MiB) 10초 간격 기록
( while true; do echo "$(date +%s) $(free -m | awk 'NR==2{print $3, $6, $7}') $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -2 | tr '\n' ' ')"; sleep 10; done ) > mem_$TAG.log 2>&1 &
MEMPID=$!
# page cache 선행 읽기: loader와 같은 파일 순서로 8개씩 병렬 (디스크 실측 5.4 GiB/s)
# (전체 prefetch 없음: roll2.sh가 대신한다)
SGLANG_PRISM_STREAM_REGISTER=${STREAM:-1} TP=2 MEM_FRAC=${MEM_FRAC:-0.90} SGLANG_PRISM_CPUINFER_THREADS=${THREADS:-94} MODEL=$CKPT \
  $K3/run_k3_h100_pref1.sh $PLAN 30113 2>&1 | tee k3_full_$TAG.log
kill $MEMPID
