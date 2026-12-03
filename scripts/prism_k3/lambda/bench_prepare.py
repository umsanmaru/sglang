#!/usr/bin/env python
"""한 layer의 prepare 구간별 시간 (CPU 전용, 랜덤 가중치). 기준 구현 vs expert 루프 병렬화."""
import sys, time, os, json
import torch
sys.path.insert(0, "sglang-k3/python")
from concurrent.futures import ThreadPoolExecutor
from sglang.srt.layers.moe.prism import formats as F
from sglang.srt.layers.moe.prism.plan import parse_plan, Proj, Tier
from sglang.srt.layers.moe.prism.index import from_bands, validate_layer, TierIndex
from sglang.srt.layers.moe.prism.kernels import gpu_store_format, cold_pack_tile_rows
from sglang.srt.layers.moe.prism.weights import FullWeights
from sglang.srt.layers.moe.prism.calib import CalibTables
LAYER = int(os.environ.get("LAYER", 46)); WORKERS = int(os.environ.get("WORKERS", 64))
torch.set_num_threads(104)
T = {}
def tm(name, fn):
    t = time.perf_counter(); r = fn(); T[name] = T.get(name, 0) + time.perf_counter() - t; return r
t0 = time.perf_counter()
plan = parse_plan(json.load(open(sys.argv[1]))); print(f"plan parsed {time.perf_counter()-t0:.0f}s", flush=True)
d = plan.dims; E, H, I = d.num_experts, d.hidden_size, d.intermediate_size
t = time.perf_counter(); calib = CalibTables.load(plan.sparsity); print(f"calib load {time.perf_counter()-t:.0f}s", flush=True)
g = torch.Generator().manual_seed(0)
def rnd(shape):   # 16 MiB 랜덤 패턴을 반복 (내용 대조가 의미 있도록 0이 아닌 값)
    n = 1
    for s in shape: n *= s
    pat = torch.randint(0, 256, (1 << 24,), dtype=torch.uint8, generator=g)
    return pat.repeat(n // pat.numel() + 1)[:n].reshape(shape).contiguous()
t = time.perf_counter()
full = FullWeights(w13=rnd((E, 2 * I, H // 2)), w2=rnd((E, H, I // 2)),
                   w13_scale=torch.randint(100, 140, (E, 2 * I, H // 32), dtype=torch.uint8, generator=g),
                   w2_scale=torch.randint(100, 140, (E, H, I // 32), dtype=torch.uint8, generator=g))
print(f"random full weights {time.perf_counter()-t:.0f}s", flush=True)
fmt = gpu_store_format(plan.kernels.gpu_warm); tile = cold_pack_tile_rows(plan.kernels.cpu_cold)

def run(tag):
    T.clear(); out = {}
    li = tm("from_bands", lambda: from_bands(plan, LAYER))
    tm("validate_layer", lambda: validate_layer(li, d, LAYER))
    for proj in Proj:
        src = fmt.proj_source(full, I, proj)
        for tier in (Tier.HOT, Tier.WARM):
            ti = li.get(proj, tier)
            if ti is None: continue
            tm("check_index", lambda: fmt.check_index(ti, "x"))
            w, s = tm(f"gather_{tier.value}", lambda: fmt.gather(src, ti, None, None))
            c = tm("calib_gather", lambda: calib.gather_index(LAYER, proj, ti, None, "x"))
            out[(proj, tier)] = (w, s, c.wn, c.pair_dot)
        ti = li.get(proj, Tier.COLD)
        real = [ti.k_rows(e) for e in range(E)]
        tm("check_index", lambda: fmt.check_index(ti, "x"))
        flat, s_flat, off, idx, real_t = tm("cold_flat", lambda: fmt.cold_flat(src, ti, real, tile))
        padded = TierIndex(row_off=off, idx=idx.to(ti.idx.dtype), contiguous=ti.contiguous)
        c = tm("calib_gather", lambda: calib.gather_index(LAYER, proj, padded, real, "x"))
        out[(proj, Tier.COLD)] = (flat, s_flat, off, idx, real_t, c.wn, c.pair_dot)
    tot = sum(T.values())
    print(f"[{tag}] layer {LAYER} total {tot:.1f}s :: " + "  ".join(f"{k} {v:.1f}" for k, v in T.items()), flush=True)
    return out


import threading
_real_map = F._expert_pool_map
def _serial_map(fn, n):
    for e in range(n): fn(e)
F._expert_pool_map = _serial_map
torch.set_num_threads(104)
base = run("기준: 순차 루프, main thread, intra-op 104")
F._expert_pool_map = _real_map
res = {}
def bg(tag):
    res[tag] = run(tag)
torch.set_num_threads(1)
for tag in ("수정판: pool 64, background thread, intra-op 1 (1회)", "수정판 (2회)"):
    t = threading.Thread(target=bg, args=(tag,)); t.start(); t.join()
new = res["수정판 (2회)"]
ok = True
for k in base:
    for a, b in zip(base[k], new[k]):
        if a is None and b is None: continue
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            ok = False; print("MISMATCH", k, a.shape, b.shape)
print("출력 일치(기준 == 수정판):", ok)
