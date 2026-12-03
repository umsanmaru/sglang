#!/bin/bash
# usage: run_12l_real.sh <tag> <gpus> <port> <stream 0|1>
cd ~/k3; source ~/miniconda3/etc/profile.d/conda.sh; conda activate prism-k3
[ "$4" = 1 ] && export SGLANG_PRISM_STREAM_REGISTER=1
date +%s > start_12l_$1
CUDA_VISIBLE_DEVICES=$2 TP=2 MEM_FRAC=0.90 SGLANG_PRISM_CPUINFER_THREADS=47 MODEL=$PWD/modelcfg/Kimi-K3-12L-real \
  sglang-k3/scripts/prism_k3/run_k3_h100.sh plans/k3/test_12L_real.json $3 2>&1 | tee k3_12l_$1.log
