#!/bin/bash
# HF cache snapshot(symlink) → 일반 디렉터리: 작은 파일은 복사, safetensors는 blob으로의 symlink
set -e
cd ~/k3
S=$(ls -d ~/.cache/huggingface/hub/models--moonshotai--Kimi-K3/snapshots/*/ | head -1); S=${S%/}
mkdir -p ckpt/Kimi-K3
for f in "$S"/*; do
  b=$(basename "$f"); [ -d "$f" ] && continue
  case "$b" in
    *.safetensors) ln -sfn "$(readlink -f "$f")" "ckpt/Kimi-K3/$b" ;;
    *) cp -L "$f" "ckpt/Kimi-K3/$b" ;;
  esac
done
ls ckpt/Kimi-K3 | grep -v "model-0"
echo "safetensors: $(ls ckpt/Kimi-K3 | grep -c safetensors), >1G resolved: $(find -L ckpt/Kimi-K3 -name '*.safetensors' -size +1G | wc -l)"
