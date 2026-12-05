#!/bin/bash
# usage: run_real.sh <plan.json> <tag>   실제 checkpoint 로딩 (~/k3 배치 가정). 같이 띄울 것: prefetch_window.sh <tag>, nodelog.sh <tag>
cd ~/k3; source ~/miniconda3/etc/profile.d/conda.sh; conda activate prism-k3
K3=sglang-k3/scripts/prism_k3
CKPT=$HOME/k3/ckpt/Kimi-K3
PLAN=$1; TAG=$2
date +%s > start_$TAG
# host 메모리(used, buff/cache, available MiB) / 쓰는 GPU 두 장(CUDA_VISIBLE_DEVICES 순서)의 메모리(MiB) 10초 간격 기록
( while true; do echo "$(date +%s) $(free -m | awk 'NR==2{print $3, $6, $7}') $(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0,1} --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; sleep 10; done ) > mem_$TAG.log 2>&1 &
MEMPID=$!
# TP_SHARD=1: expert를 rank마다 절반씩 나눈다 (warm을 GPU 두 장의 PCIe로 읽는다). THREADS는 머신 전체 값이고
# rank 수로 나뉜다. 이때는 rank 0·1이 모두 checkpoint 전체를 읽는다.
# page cache는 prefetch_window.sh가 읽는 위치 앞 일부만 채운다 (전체를 미리 읽으면 RAM이 차 THP 할당이 실패한다)
SGLANG_PRISM_STREAM_REGISTER=${STREAM:-1} SGLANG_PRISM_TP_SHARD=${TP_SHARD:-0} TP=${TP:-2} MEM_FRAC=${MEM_FRAC:-0.90} SGLANG_PRISM_CPUINFER_THREADS=${THREADS:-94} MODEL=$CKPT \
  K3_NUMACTL=${K3_NUMACTL:---interleave=all} $K3/run_k3_h100.sh $PLAN 30113 ${EXTRA_ARGS:-} 2>&1 | tee k3_full_$TAG.log
kill $MEMPID
