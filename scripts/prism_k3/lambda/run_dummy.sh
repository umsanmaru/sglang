#!/bin/bash
cd ~/k3; source ~/miniconda3/etc/profile.d/conda.sh; conda activate prism-k3
K3=sglang-k3/scripts/prism_k3
date +"START %s"
DUMMY=1 TP=2 MODEL=$PWD/modelcfg/Kimi-K3-12L $K3/run_k3_h100.sh plans/k3/k3_12L_h0_w05_mxfp4.json 30113 2>&1 | tee k3_smoke.log
