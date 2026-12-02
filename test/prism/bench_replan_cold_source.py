"""Micro-benchmark: turn re-plan staging time of cold-tier blocks, kt cold slab vs checkpoint (CPU only).

Synthetic layers at DeepSeek-V4-Flash expert dims (hidden 4096, inter 2048), packed by the real kt loader
(kt_tile_k2_mxfp4) with one kt node instance per NUMA node, a matching safetensors checkpoint on disk, and
one job of ~N random cold blocks.  The checkpoint is read once untimed first (page cache warm), then each
source x staging path is timed `--reps` times.  Not a model measurement: no warm store, no GPU.

    python bench_replan_cold_source.py --blocks 10000 --layers 4 --experts 32 --ckpt-dir /tmp/x
"""
import argparse
import os
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_turn_replan_cold_slab as t  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=10000)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--inter", type=int, default=2048)
    ap.add_argument("--warm-frac", type=float, default=0.125, help="leading K fraction kept warm (rest cold)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--threads", type=int, default=4, help="kt threads per node (load only)")
    a = ap.parse_args()

    from sglang.srt.layers.moe.prism import turn_replan as tr
    from sglang.srt.layers.moe.prism.formats import MXFP4
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static

    # re-target the test module's geometry (its helpers read these globals)
    t.E, t.H, t.I, t.LAYERS = a.experts, a.hidden, a.inter, a.layers
    t.K.update(gate=a.hidden, up=a.hidden, down=a.inter)
    t.N.update(gate=a.inter, up=a.inter, down=a.hidden)
    nn = numa_node_count()
    wgu, wdn = int(a.hidden * a.warm_frac) // 32 * 32, int(a.inter * a.warm_frac) // 32 * 32
    gu = [[0, wgu, "warm"], [wgu, a.hidden, "cold"]]
    dn = [[0, wdn, "warm"], [wdn, a.inter, "cold"]]
    t.GU, t.DN = [gu] * a.experts, [dn] * a.experts

    def shards(p):
        n = t.N[p]
        step = n // nn // 256 * 256
        cuts = [i * step for i in range(nn)] + [n]
        return [[i, cuts[i], cuts[i + 1]] for i in range(nn)]
    t._shards = lambda _nn, p: shards(p)
    os.makedirs(a.ckpt_dir, exist_ok=True)
    import pathlib

    tmp_path = pathlib.Path(a.ckpt_dir)
    t0 = time.perf_counter()
    calib, cpath = t.make_calib(tmp_path, a.layers)
    plan = t.make_plan(cpath, nn, a.layers)
    weights = {l: t.make_weights(l) for l in range(a.layers)}
    ckpt = t.write_ckpt(tmp_path / "ckpt", weights)
    cold = t.make_cold_backend(plan, calib, weights, nn, cpuinfer_threads=a.threads)
    del weights
    print(f"setup {time.perf_counter() - t0:.1f} s: {a.layers} layers x {a.experts} experts, {nn} kt node(s)", flush=True)
    kt = SimpleNamespace(nn=nn, plan=plan, cold=cold, ckpt=ckpt, tmp=tmp_path)

    rps = {src: t.make_replanner(kt, settings=t.S(COLD_SOURCE=src)) for src in ("file", "slab")}
    assert rps["slab"].cold_source == "slab", rps["slab"].cold_source_reason
    print("slab:", rps["slab"].cold_source_reason, flush=True)
    # one job: `blocks` random cold blocks over every (layer, proj)
    rng = np.random.default_rng(0)
    cand = [(l, p, e, b) for l in range(a.layers) for p in tr.PROJS
            for e in range(a.experts) for b in np.nonzero(rps["file"].base_tier[p][l, e] == 2)[0]]
    pick = sorted(cand[i] for i in rng.choice(len(cand), size=min(a.blocks, len(cand)), replace=False))

    def make_job(rp):
        job = tr.Job(seq=1, t_start=0.0)
        nstage = {p: 0 for p in tr.PROJS}
        for l, p, e, b in pick:
            job.adds.setdefault((l, p), []).append((e, int(b), nstage[p]))
            nstage[p] += 1
        job.staged = rp._staging_views(nstage, False)
        return job

    nbytes = sum(rps["file"].blk_bytes[p] for _, p, _, _ in pick)
    print(f"job: {len(pick)} cold blocks, {nbytes / 2**20:.0f} MiB staged", flush=True)
    rps["file"]._stage_light(make_job(rps["file"]))          # warm the page cache (untimed)
    ref = None
    for src in ("file", "slab"):
        for mode in ("light", "torch"):
            rp = rps[src]
            ts = []
            for _ in range(a.reps):
                job = make_job(rp)
                t1 = time.perf_counter()
                (rp._stage_light if mode == "light" else rp._stage_torch)(job)
                ts.append(time.perf_counter() - t1)
            if ref is None:
                ref = job
            else:
                assert all(torch.equal(job.staged[p][0], ref.staged[p][0]) for p in tr.PROJS), (src, mode)
            med = statistics.median(ts)
            print(f"{src:4s} {mode:5s}: stage_s median {med:.3f} s (min {min(ts):.3f}, max {max(ts):.3f}), "
                  f"{nbytes / med / 1e9:.2f} GB/s of staged bytes", flush=True)


if __name__ == "__main__":
    main()
