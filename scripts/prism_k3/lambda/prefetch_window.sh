#!/bin/sh
# 읽는 위치보다 WIN shard 앞까지만 page cache를 병렬로 채우고, 다 읽은 shard의 cache는 버린다.
# (모델 메모리 + page cache가 RAM 전체에 닿으면 THP 할당이 실패해 prepare가 느려진다)
# 읽는 위치는 가장 느린 rank 기준이다: rank 0의 진행 막대(| k/96)와, rank마다 "layer N: all ... loaded"로
# 추정한 shard 위치(N * 96 / 93) 중 작은 값. TP shard(SGLANG_PRISM_TP_SHARD=1)에서는 rank마다 checkpoint 전체를
# 읽는데 rank 0만 보고 앞의 shard를 버리면, 뒤처진 rank가 disk에서 한 줄기로 다시 읽는다 (2026-12-05 실측).
T=$1; WIN=${2:-10}; cd $HOME/k3; done_to=0
ls ckpt/Kimi-K3/*.safetensors | sort > /tmp/shards_$T
slowest() {
  k=$(grep -a -o "| [0-9]*/96" k3_full_$T.log 2>/dev/null | tail -1 | tr -dc "0-9/" | cut -d/ -f1); [ -z "$k" ] && k=0
  for r in $(grep -a -o "TP[0-9]*\] \[prism\] layer [0-9]*: all" k3_full_$T.log 2>/dev/null | cut -d] -f1 | sort -u); do
    n=$(grep -a "$r\] \[prism\] layer [0-9]*: all" k3_full_$T.log | tail -1 | sed "s/.*layer \([0-9]*\): all.*/\1/")
    [ -n "$n" ] && kr=$(( n * 96 / 93 )) && [ "$kr" -lt "$k" ] && k=$kr
  done
  echo $k
}
while tmux has-session -t k3real 2>/dev/null; do
  k=$(slowest)
  if [ "$k" -ge 96 ]; then
    # 모든 rank가 끝났는지: rank 수만큼 layer 92(마지막)의 loaded 줄이 있어야 한다
    nr=$(grep -a -o "TP[0-9]*\] \[prism\] layer [0-9]*: all" k3_full_$T.log | cut -d] -f1 | sort -u | wc -l)
    nd=$(grep -a -c "\] \[prism\] layer 92: all" k3_full_$T.log)
    [ "$nd" -ge "$nr" ] && break
    k=95
  fi
  while [ $done_to -lt $((k-1)) ]; do done_to=$((done_to+1)); dd if=$(sed -n "${done_to}p" /tmp/shards_$T) iflag=nocache count=0 status=none; done
  sed -n "$((k+1)),$((k+WIN))p" /tmp/shards_$T | xargs -P 8 -I{} dd if={} of=/dev/null bs=16M status=none
  sleep 1
done
while [ $done_to -lt 96 ]; do done_to=$((done_to+1)); dd if=$(sed -n "${done_to}p" /tmp/shards_$T) iflag=nocache count=0 status=none; done
