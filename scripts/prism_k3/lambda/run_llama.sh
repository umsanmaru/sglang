#!/bin/bash
# llama.cpp Kimi-K3 UD-Q8_K_XL, H100 x4 (GPU 0,1,4,5). usage: run_llama.sh <tag> [extra args]
TAG=$1; shift
cd ~/k3
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,4,5}
M=~/k3/gguf/UD-Q8_K_XL/Kimi-K3-UD-Q8_K_XL-00001-of-00034.gguf
OT=${OT:-"blk\.(1|2|3)\.ffn_.*_exps\.=CUDA0,blk\.(24|25|26)\.ffn_.*_exps\.=CUDA1,blk\.(47|48|49)\.ffn_.*_exps\.=CUDA2,blk\.(70|71|72)\.ffn_.*_exps\.=CUDA3,ffn_.*_exps\.=CPU"}
date +%s > start_llama_$TAG
( while true; do echo "$(date +%s) $(free -m | awk "NR==2{print \$3, \$6, \$7}") $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits | tr "\n" " ")"; sleep 10; done ) > mem_llama_$TAG.log 2>&1 &
MP=$!
echo "OT=$OT ARGS=$*" > cmd_llama_$TAG.txt
~/k3/llama.cpp-main/build/bin/llama-server -m $M --host 127.0.0.1 --port 30114 -ngl 999 -sm layer -ts 1,1,1,1 \
  -ot "$OT" --no-repack -t ${T:-104} -c 8192 -np 1 --jinja --no-warmup "$@" 2>&1 | tee llama_$TAG.log
kill $MP
