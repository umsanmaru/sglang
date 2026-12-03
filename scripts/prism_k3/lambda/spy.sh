#!/bin/sh
# 로딩 초반 12분 동안 20초마다 rank 0의 Python stack을 남긴다 (읽기/등록 다툼 원인 조사)
T=$1; sleep 1
P=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | head -1 | cut -d, -f1)
for i in $(seq 1 120); do echo "=== $(date +%T)"; sudo -n $HOME/miniconda3/envs/prism-k3/bin/py-spy dump --pid $P 2>&1 | grep -v "^$" | cut -c1-140; sleep 5; done > $HOME/k3/spy_$T.log 2>&1
