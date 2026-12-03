#!/bin/sh
# 읽는 위치보다 WIN shard 앞까지만 page cache를 병렬로 채우고, 다 읽은 shard의 cache는 버린다.
# (모델 메모리 + page cache가 RAM 전체에 닿으면 THP 할당이 실패해 prepare가 느려진다)
T=$1; WIN=${2:-10}; cd $HOME/k3; done_to=0
ls ckpt/Kimi-K3/*.safetensors | sort > /tmp/shards_$T
while tmux has-session -t k3real 2>/dev/null; do
  k=$(grep -a -o "| [0-9]*/96" k3_full_$T.log 2>/dev/null | tail -1 | tr -dc "0-9/" | cut -d/ -f1)
  [ -z "$k" ] && k=0; [ "$k" -ge 96 ] && break
  while [ $done_to -lt $((k-1)) ]; do done_to=$((done_to+1)); dd if=$(sed -n "${done_to}p" /tmp/shards_$T) iflag=nocache count=0 status=none; done
  sed -n "$((k+1)),$((k+WIN))p" /tmp/shards_$T | xargs -P 8 -I{} dd if={} of=/dev/null bs=16M status=none
  sleep 1
done
while [ $done_to -lt 96 ]; do done_to=$((done_to+1)); dd if=$(sed -n "${done_to}p" /tmp/shards_$T) iflag=nocache count=0 status=none; done
