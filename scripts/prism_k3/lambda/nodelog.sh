#!/bin/sh
# 10초마다: epoch, node0 free/anon/shmem/file GiB, node1 free/anon GiB, 등록된 layer 수, node1 shmem/file GiB
T=$1; cd $HOME/k3
g(){ awk -v k="$2:" "\$3==k{printf \"%d \", \$4/1048576}" /sys/devices/system/node/node$1/meminfo; }
while tmux has-session -t k3real 2>/dev/null; do
  echo "$(date +%s) $(g 0 MemFree)$(g 0 AnonPages)$(g 0 Shmem)$(g 0 FilePages)$(g 1 MemFree)$(g 1 AnonPages)$(grep -a -c "registered (" k3_full_$T.log 2>/dev/null) $(g 1 Shmem)$(g 1 FilePages)"
  sleep 10
done > node_$T.log
