#!/usr/bin/env python
"""shard 읽기 처리량. safe_open().get_tensor()는 mmap 뷰만 돌려주므로(읽지 않음) 실제 읽기는 복사 시점에 난다.
usage: bench_read.py <mode> <threads> <first> <n> [cold]
  mode main   : loader thread는 뷰만 만들고, 소비 thread 하나가 복사한다 (현재 동작)
  mode worker : worker thread가 clone으로 실제 메모리에 올리고, 소비 thread가 한 번 더 복사한다
  cold        : 측정 전에 해당 파일의 page cache를 버린다 (디스크 한계 측정)"""
import sys, time, glob, os, collections, itertools, concurrent.futures as cf
import safetensors, torch
mode, T, first, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); cold = len(sys.argv) > 5
torch.set_num_threads(1)
files = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--moonshotai--Kimi-K3/snapshots/*/*.safetensors")))[first:first + n]
if cold:
    for p in files:
        fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
def load(p):
    with safetensors.safe_open(p, framework="pt", device="cpu") as f:
        d = {k: f.get_tensor(k) for k in f.keys()}
    if mode == "worker":
        d = {k: v.clone() for k, v in d.items()}
    return d
t0 = time.perf_counter(); nbytes = 0
with cf.ThreadPoolExecutor(max_workers=T) as ex:
    it = iter(files); pending = collections.deque(ex.submit(load, p) for p in itertools.islice(it, T + 1))
    while pending:
        sd = pending.popleft().result()
        nx = next(it, None)
        if nx is not None: pending.append(ex.submit(load, nx))
        for k in sd:
            t = sd[k]; nbytes += t.numel() * t.element_size(); t.clone()
        del sd
dt = time.perf_counter() - t0
print(f"mode={mode} threads={T} files={n} (from {first}) cold={cold}: {nbytes/1e9:.1f} GB in {dt:.1f}s = {nbytes/1e9/dt:.2f} GB/s", flush=True)
