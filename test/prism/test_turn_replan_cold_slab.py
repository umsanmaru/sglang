"""turn_replan cold source = kt's cold slab (cold_slab_reader.py) -- CPU tests.

* Reader vs the checkpoint reader, bit for bit (BlockReader.blocks_np), on weights packed by the real kt loader
  (TILE_MXFP4_MOE_TP, cpu_cold kt_tile_k2_mxfp4): gate/up/down shapes, 1 and 2 NUMA-node layouts (the 2-node
  one with a down shard order that is not node order), experts with few / many / no cold blocks, first / last
  blocks, unsorted block lists.  Plus a numpy emulation of kt's packer (runs without kt).
* Re-planner wiring: source selection (auto / slab / file), staging from the slab == staging from the
  checkpoint (light and default paths, and the load-time fill), the start-up self-check (mismatch -> ERROR +
  fallback to the checkpoint, strict-mode stop), COLD_SOURCE=slab with no usable slab -> start-up error,
  stats row / status fields, configuration parsing.
* Reset (POST /prism/reset) with the slab source: the restore job reads its cold blocks from the slab, the
  reset row carries the cold-source fields, and the arena returns bit for bit to a fresh re-planner's.
"""
from __future__ import annotations

import json
import logging
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.layers.moe.prism import cold_slab_reader as csr
from sglang.srt.layers.moe.prism import turn_replan as tr
from sglang.srt.layers.moe.prism.runtime.config import PrismEnvConfig, ReplanSettings

KT = "kt_tile_k2_mxfp4"
E, H, I, TOPK, LAYERS = 6, 1024, 512, 2, 2          # gate/up: N 512, K 1024 (32 blocks); down: N 1024, K 512
P = tr.PROJS
K = {"gate": H, "up": H, "down": I}
N = {"gate": I, "up": I, "down": H}
NG, GRID, PMAX, RENORM = 21, 0.05, 0.9, 1

# (gate/up bands, down bands) per expert: many / few (last only) / first only / scattered / none / most
GU = [[[0, 1024, "cold"]],
      [[0, 992, "warm"], [992, 1024, "cold"]],
      [[0, 32, "cold"], [32, 1024, "warm"]],
      [[0, 256, "cold"], [256, 512, "warm"], [512, 768, "cold"], [768, 1024, "warm"]],
      [[0, 1024, "warm"]],
      [[0, 64, "warm"], [64, 1024, "cold"]]]
DN = [[[0, 480, "warm"], [480, 512, "cold"]],
      [[0, 512, "cold"]],
      [[0, 32, "cold"], [32, 512, "warm"]],
      [[0, 96, "warm"], [96, 160, "cold"], [160, 352, "warm"], [352, 512, "cold"]],
      [[0, 512, "cold"]],
      [[0, 512, "warm"]]]


def S(**env):
    return PrismEnvConfig({f"SGLANG_PRISM_REPLAN_{k}": str(v) for k, v in env.items()}).replan_settings()


def _shards(nn, p):
    if nn == 1:
        return [[0, 0, N[p]]]
    if p == "down":       # node 0 holds the upper 256 rows: N order != node order, and uneven shards
        return [[1, 0, 768], [0, 768, 1024]]
    return [[0, 0, 256], [1, 256, 512]]


def _cold_blocks(bands, p):
    """Checkpoint block ids of the cold bands, ascending."""
    return [b for s, e_, t in bands if t == "cold" for b in range(s // 32, e_ // 32)]


def _tiers(p):
    """[E, nb] base tier per block (1 warm, 2 cold) of the plan above."""
    nb = K[p] // 32
    t = np.ones((E, nb), np.uint8)
    for e in range(E):
        t[e, _cold_blocks((GU if p != "down" else DN)[e], p)] = 2
    return t


def make_plan(calib_path, nn, layers=LAYERS):
    from sglang.srt.layers.moe.prism.plan import parse_plan, validate_static

    def ent(bands, p):
        d = {"bands": bands, "p": 0.5, "lambda": 4.0}
        if any(t == "cold" for _, _, t in bands):
            d["cold_shards"] = _shards(nn, p)
        return d
    ov = [{"layer": l, "expert": e, "gate": ent(GU[e], "gate"), "up": ent(GU[e], "up"), "down": ent(DN[e], "down")}
          for l in range(layers) for e in range(E)]
    raw = {"schema_version": 2, "model_id": "test/tiny-mxfp4-coldslab",
           "dims": {"hidden_size": H, "intermediate_size": I, "num_layers": layers, "num_experts": E,
                    "top_k": TOPK, "dtype": "bfloat16"},
           "kernels": {"gpu_warm": "gemv_worklist_mxfp4", "cpu_cold": KT},
           "overrides": ov,
           "sparsity": {"score": "k2wl2", "calib": {"path": calib_path, "sha256": "a" * 64},
                        "pmax": PMAX, "grid": GRID, "ng": NG, "renorm_it": RENORM}}
    plan = parse_plan(raw)
    validate_static(plan)
    return plan


def make_calib(tmp_path, layers=LAYERS):
    from sglang.srt.layers.moe.prism.calib import CalibTables
    from sglang.srt.layers.moe.prism.plan import CalibRef, SparsitySpec

    g = torch.Generator().manual_seed(5)
    blob = {"wn_g": torch.rand(layers, E, H, generator=g) + 0.5, "wn_u": torch.rand(layers, E, H, generator=g) + 0.5,
            "wn_d": torch.rand(layers, E, I, generator=g) + 0.5,
            "cg": torch.randn(layers, E, H // 2, generator=g) * 0.1,
            "cu": torch.randn(layers, E, H // 2, generator=g) * 0.1,
            "cd": torch.randn(layers, E, I // 2, generator=g) * 0.1}
    for k in ("tg2l", "tu2l", "td2l"):
        blob[k] = torch.full((layers, E, NG), 0.05)
    path = tmp_path / "calib.pt"
    torch.save(blob, path)
    spec = SparsitySpec(score="k2wl2", calib=CalibRef(path=str(path), sha256="a" * 64),
                        pmax=PMAX, grid=GRID, ng=NG, renorm_it=RENORM)
    return CalibTables.load(spec, verify_digest=False), str(path)


def make_weights(layer):
    """Checkpoint-form weights of one layer: codes u8 [E, N, K/2], E8M0 scale bytes u8 [E, N, K/32] (full range)."""
    g = np.random.default_rng(100 + layer)
    w13 = g.integers(0, 256, (E, 2 * I, H // 2), dtype=np.uint8)
    w2 = g.integers(0, 256, (E, H, I // 2), dtype=np.uint8)
    s13 = g.integers(1, 255, (E, 2 * I, H // 32), dtype=np.uint8)
    s2 = g.integers(1, 255, (E, H, I // 32), dtype=np.uint8)
    return dict(w13=torch.from_numpy(w13), w2=torch.from_numpy(w2), w13_scale=torch.from_numpy(s13),
                w2_scale=torch.from_numpy(s2))


def write_ckpt(path, weights, scale_dtype="F8_E8M0"):
    """DeepSeek-V4-named safetensors checkpoint of `weights` ({layer: make_weights(layer)})."""
    hdr, blobs, off, names = {}, [], 0, {}
    for l, w in weights.items():
        i_ = w["w13"].shape[1] // 2
        for e in range(w["w13"].shape[0]):
            parts = (("w1", w["w13"][e, :i_], w["w13_scale"][e, :i_]), ("w3", w["w13"][e, i_:], w["w13_scale"][e, i_:]),
                     ("w2", w["w2"][e], w["w2_scale"][e]))
            for name, c, s in parts:
                for kind, arr, dt in (("weight", c, "I8"), ("scale", s, scale_dtype)):
                    key = f"layers.{l}.ffn.experts.{e}.{name}.{kind}"
                    b = np.ascontiguousarray(arr.numpy()).tobytes()
                    hdr[key] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
                    blobs.append(b); off += len(b); names[key] = "model-00001.safetensors"
    h = json.dumps(hdr).encode()
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "model-00001.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(h))); fh.write(h)
        for b in blobs:
            fh.write(b)
    with open(path / "model.safetensors.index.json", "w") as fh:
        json.dump({"weight_map": names}, fh)
    return str(path)


def make_cold_backend(plan, calib, weights, nn, cpuinfer_threads=2):
    """KtColdBackend with `nn` kt node instances (a synthetic NUMA map when the box has fewer nodes, the way
    SGLANG_PRISM_NUMA_MAP=0,0 does), every layer of `weights` loaded through the real kt loader."""
    from kt_kernel import kt_kernel_ext

    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

    cfg = kt_kernel_ext.WorkerPoolConfig()
    cfg.subpool_count = nn
    cfg.subpool_numa_map = list(range(nn)) if numa_node_count() >= nn else [0] * nn
    cfg.subpool_thread_count = [cpuinfer_threads] * nn
    cold = KtColdBackend(plan, max_tokens=8, num_numa_nodes=nn, cpuinfer=kt_kernel_ext.CPUInfer(cfg))
    cold.keep_replan_index = True
    for l, w in weights.items():
        prepared = prepare_layer_weights(l, plan=plan, calib=calib, pin_memory=False, **w)
        cold.load_layer(l, prepared.cold, prepared.thr)
    return cold


@pytest.fixture(scope="module", params=[1, 2], ids=["1node", "2node"])
def kt_setup(request, tmp_path_factory):
    from kt_support import cold_kernel_available

    if not cold_kernel_available(KT):
        pytest.skip(f"kt-kernel build has no {KT!r} cold operator")
    nn = request.param
    tmp = tmp_path_factory.mktemp(f"coldslab{nn}")
    calib, cpath = make_calib(tmp)
    plan = make_plan(cpath, nn)
    weights = {l: make_weights(l) for l in range(LAYERS)}
    cold = make_cold_backend(plan, calib, weights, nn)
    ckpt = write_ckpt(tmp / "ckpt", weights)
    return SimpleNamespace(nn=nn, plan=plan, calib=calib, weights=weights, cold=cold, ckpt=ckpt, tmp=tmp)


def _proj(p):
    from sglang.srt.layers.moe.prism.plan import Proj

    return {"gate": Proj.GATE, "up": Proj.UP, "down": Proj.DOWN}[p]


def _reader(kt):
    r = csr.ColdSlabReader(N, K, E)
    for l in range(LAYERS):
        for p in P:
            r.add(l, p, kt.cold.replan_cold_slabs(l, _proj(p)))
    return r


# ── reader vs checkpoint, real kt packing ──────────────────────────────────
def test_slab_blocks_bit_exact_vs_checkpoint(kt_setup):
    kt = kt_setup
    r, f = _reader(kt), tr.BlockReader(kt.ckpt)
    rng = np.random.default_rng(1)
    n_checked = 0
    for l in range(LAYERS):
        for p in P:
            for e in range(E):
                want = _cold_blocks((GU if p != "down" else DN)[e], p)
                assert sorted(np.nonzero(r.cols(l, p)[e] >= 0)[0].tolist()) == want, (l, p, e)
                if not want:
                    continue
                lists = [want, [want[0]], [want[-1]], list(rng.permutation(want)[: max(1, len(want) // 3)])]
                for bl in lists:
                    c, s = r.blocks_np(l, e, p, bl)
                    rc, rs = f.blocks_np(l, e, p, bl)
                    assert c.shape == (len(bl), 16, N[p]) and s.shape == (len(bl), 1, N[p])
                    assert np.array_equal(c, rc), (l, p, e, bl)
                    assert np.array_equal(s, rs), (l, p, e, bl)
                    n_checked += len(bl)
    assert n_checked > 300


def test_node_layout_comes_from_the_descriptors(kt_setup):
    kt = kt_setup
    r = _reader(kt)
    if kt.nn == 1:
        assert r.node_layout(0, "gate") == [(0, 0, 512)] and r.node_layout(0, "down") == [(0, 0, 1024)]
    else:
        assert r.node_layout(0, "gate") == [(0, 0, 256), (1, 256, 256)]
        assert r.node_layout(0, "down") == [(1, 0, 768), (0, 768, 256)]       # N order, not node order


def test_gather_into_scattered_staging_rows(kt_setup):
    """Non-contiguous staging indices (the warm/cold interleave of a real job) take the scatter path."""
    kt = kt_setup
    r, f = _reader(kt), tr.BlockReader(kt.ckpt)
    bl = _cold_blocks(GU[3], "up")[:5]
    js = np.array([7, 2, 9, 0, 4])
    dc = np.zeros((10, 16, N["up"]), np.uint8); ds = np.zeros((10, 1, N["up"]), np.uint8)
    nbytes = r.gather(1, 3, "up", bl, dc, ds, js)
    rc, rs = f.blocks_np(1, 3, "up", bl)
    assert nbytes == 5 * (16 * N["up"] + N["up"])
    assert np.array_equal(dc[js], rc) and np.array_equal(ds[js], rs)
    assert not dc[[1, 3, 5, 6, 8]].any()
    with pytest.raises(KeyError):
        r.gather(1, 4, "up", [0], dc, ds, [0])          # expert 4 has no cold gate/up rows


def test_reader_refuses_what_it_cannot_read(kt_setup):
    kt = kt_setup
    d = kt.cold.replan_cold_slabs(0, _proj("gate"))
    r = csr.ColdSlabReader(N, K, E)
    for bad, msg in ((dict(d, layout="kt_fp4"), "layout"),
                     (dict(d, slabs=[dict(s, k=[k + 32 for k in s["k"]]) for s in d["slabs"]]), "k"),
                     (dict(d, slabs=d["slabs"][:1]) if kt.nn == 2 else dict(d, slabs=[]), "shard|no node"),
                     (dict(d, slabs=[dict(s, bytes=4096) for s in d["slabs"]]), "fit"),
                     (None, "exposes no")):
        with pytest.raises(csr.SlabUnavailable, match=msg):
            r.add(0, "gate", bad)
    assert not r.covers(0, "gate")


# ── numpy emulation of kt's packer (no kt needed) ──────────────────────────
def _pack_expert(codes_nk2, scales_e8):
    """kt TILE_MXFP4 BufferB bytes of one node's expert block (ktm4_pack_codes / ktm4_pack_scales_bf16)."""
    n_, k2 = codes_nk2.shape
    k_ = 2 * k2
    nn_ = np.arange(n_)[:, None]; pp = np.arange(k2)[None, :]
    off = (nn_ & 63) + (pp & 15) * 64 + ((nn_ >> 6) & 3) * 1024 + (pp >> 4) * 4096 + (nn_ >> 8) * 4096 * (k_ // 32)
    dst = np.zeros(n_ * k2, np.uint8)
    dst[off.ravel()] = codes_nk2.ravel()
    bf16 = scales_e8.astype(np.uint16) << 7
    s = ((bf16 >> 7) & 0xFF).astype(np.uint8).T.copy()
    pad = (n_ * k2 + 63) // 64 * 64
    return np.concatenate([dst, np.zeros(pad - n_ * k2, np.uint8), s.ravel()])


@pytest.mark.parametrize("shards", [[(0, 0, 512)], [(0, 256, 256), (1, 0, 256)]], ids=["1node", "2node"])
def test_reader_on_emulated_kt_slab(shards):
    rng = np.random.default_rng(3)
    Nn, Kk, Ee = 512, 512, 3
    ck = rng.integers(0, 256, (Ee, Nn, Kk // 2), dtype=np.uint8)
    sc = rng.integers(1, 255, (Ee, Nn, Kk // 32), dtype=np.uint8)
    cold = [np.array([5, 1, 9, 15]), np.array([], np.int64), np.arange(16)]      # cold-index order per expert
    ro = np.r_[0, np.cumsum([32 * len(c) for c in cold])]
    ki = np.concatenate([(c[:, None] * 32 + np.arange(32)).ravel() for c in cold if len(c)])
    keep, slabs = [], []
    for node, n0, n in shards:
        blocks, eo = [], [0]
        for e in range(Ee):
            if len(cold[e]):
                src = ck[e, n0:n0 + n].reshape(n, Kk // 32, 16)[:, cold[e]].reshape(n, -1)
                blk = _pack_expert(src, sc[e, n0:n0 + n][:, cold[e]])
            else:
                blk = np.zeros(0, np.uint8)
            blk = np.concatenate([blk, np.zeros((-len(blk)) % 64, np.uint8)])
            blocks.append(blk); eo.append(eo[-1] + len(blk))
        buf = np.concatenate(blocks + [np.zeros(4096, np.uint8)])
        keep.append(buf)
        slabs.append({"node": node, "n_start": n0, "n": n, "ptr": buf.ctypes.data, "bytes": buf.size,
                      "expert_off": eo, "k": [32 * len(c) for c in cold]})
    r = csr.ColdSlabReader({"gate": Nn}, {"gate": Kk}, Ee)
    r.add(0, "gate", {"layout": "kt_tile4", "index": (ro, ki, np.diff(ro)), "slabs": slabs, "owner": keep})
    for e in (0, 2):
        bl = list(rng.permutation(cold[e]))
        c, s = r.blocks_np(0, e, "gate", bl)
        b = np.asarray(bl)
        assert np.array_equal(c, ck[e].reshape(Nn, Kk // 32, 16)[:, b, :].transpose(1, 2, 0))
        assert np.array_equal(s, sc[e][:, b].T[:, None, :])
    assert (r.cols(0, "gate")[1] < 0).all()
    assert r.cols(0, "gate")[0, [5, 1, 9, 15]].tolist() == [0, 1, 2, 3]


def test_block_columns_rejects_partial_and_unaligned_runs():
    # expert 0: 64 real rows = blocks 2 and 0 (cold order); expert 1: 48 real rows padded to 64 (a partial block)
    ro = np.array([0, 64, 128]); real = np.array([64, 48])
    ki = np.concatenate([np.arange(64, 96), np.arange(0, 32), np.arange(32, 80), np.zeros(16, np.int64)])
    c = csr.block_columns(ro, ki, real, 2, 4)
    assert c[0].tolist() == [1, -1, 0, -1]
    assert c[1].tolist() == [-1, 0, -1, -1]          # block 1 whole; block 2 has only 48-32 = 16 real rows


# ── re-planner wiring ──────────────────────────────────────────────────────
def _asset(path, layers=None):
    """Re-plan asset whose base tiers are the plan's (the solver arrays are a trivial stub)."""
    layers = LAYERS if layers is None else layers
    arrs = {}
    for p in P:
        arrs[f"tier_{p}"] = np.broadcast_to(_tiers(p), (layers, E, K[p] // 32)).copy()
        arrs[f"order_{p}"] = np.tile(np.arange(K[p] // 32, dtype=np.uint8), (layers, E, 1))
        arrs[f"qblk_{p}"] = np.ones((layers, E, K[p] // 32), np.float16)
    np.savez(path, lat=np.array([1.0]), pers=np.array([1.0]), reg=np.array([0], np.int32), hh=np.array([0], np.int32),
             hw=np.array([0], np.int32), r_layer=np.array([0], np.int16), r_expert=np.array([0], np.int16),
             r_proj=np.array([0], np.int8), f_old=np.full((layers, E), TOPK / E), budget=np.array(1e12),
             pinned=np.array(0.0), **arrs)
    return str(path)


def make_replanner(kt, settings=None, cold=None, reader=None, on_fatal=None, ckpt=True):
    """TurnReplanner on CPU over the real kt cold backend (no warm runners: warm blocks come from the file)."""
    from sglang.srt.layers.moe.prism.formats import MXFP4

    rp = tr.TurnReplanner(_asset(kt.tmp / "asset.npz"), kt.ckpt if ckpt else None, "cpu", fmt=MXFP4,
                          budget_bytes=LAYERS * 3 * 64 * (17 * H), num_layers=LAYERS, num_experts=E, top_k=TOPK,
                          hidden=H, inter=I, settings=settings or ReplanSettings(), on_fatal=on_fatal)
    if reader is not None:
        rp.reader = reader
    empty = SimpleNamespace(gateup={}, down={})
    for l in range(LAYERS):
        rp.register_layer(l, empty, cold if cold is not None else kt.cold)
    return rp


def _job(rp, with_warm=True):
    """A job adding every cold block (+ two warm ones per key, staged in between) of every (layer, proj)."""
    job = tr.Job(seq=1, t_start=0.0)
    nstage = {p: 0 for p in P}
    for l in range(LAYERS):
        for p in P:
            t = rp.base_tier[p][l]
            eb = [(e, b) for e in range(E) for b in range(t.shape[1]) if t[e, b] == 2]
            if with_warm:
                warm = [(e, b) for e in range(E) for b in range(t.shape[1]) if t[e, b] == 1][::17][:2]
                eb = sorted(eb + warm)
            job.adds[(l, p)] = [(e, b, nstage[p] + i) for i, (e, b) in enumerate(eb)]
            nstage[p] += len(eb)
    job.staged = rp._staging_views(nstage, False)
    return job


def test_auto_selects_slab_after_self_check(kt_setup, caplog):
    with caplog.at_level(logging.INFO, logger=tr.__name__):
        rp = make_replanner(kt_setup)
    assert rp.cold_source == "slab", rp.cold_source_reason
    assert "self-check" in rp.cold_source_reason and "bit-exact" in rp.cold_source_reason
    msgs = [m for m in caplog.messages if "cold source" in m]
    assert len(msgs) == 1 and "kt cold slab" in msgs[0]
    st = rp.status()
    assert st["cold_source"] == "slab" and st["cold_source_reason"] == rp.cold_source_reason


@pytest.mark.parametrize("light", [True, False], ids=["light", "default"])
def test_staging_from_slab_equals_staging_from_file(kt_setup, light):
    rs = make_replanner(kt_setup)
    rf = make_replanner(kt_setup, settings=S(COLD_SOURCE="file"))
    assert (rs.cold_source, rf.cold_source) == ("slab", "file")
    js, jf = _job(rs), _job(rf)
    (rs._stage_light if light else rs._stage_torch)(js)
    (rf._stage_light if light else rf._stage_torch)(jf)
    ncold = sum(int((rs.base_tier[p][l, [e for e, _, _ in v], [b for _, b, _ in v]] == 2).sum())
                for (l, p), v in js.adds.items())
    assert js.n_from_slab == ncold > 0 and jf.n_from_slab == 0
    for p in P:
        assert torch.equal(js.staged[p][0], jf.staged[p][0]), p
        assert torch.equal(js.staged[p][1], jf.staged[p][1]), p


def test_load_time_fill_and_stats_row_use_the_slab(kt_setup, monkeypatch):
    """The prior-only fill (default staging path, unbounded) reads cold blocks from the slab; the stats row
    records the source, the cold bytes and stage_s.  Same placement and bytes as the file source."""
    rows, arenas = {}, {}
    for src in ("slab", "file"):
        rp = make_replanner(kt_setup, settings=S(COLD_SOURCE=src))
        assert rp.cold_source == src

        def target(f, rp=rp):
            tgt, vals = {}, {}
            for p in P:
                vals[p] = np.ones((LAYERS, E, K[p] // 32))
                for l in range(LAYERS):
                    t = rp.base_tier[p][l]
                    tgt[(l, p)] = [(e, b) for e in range(E) for b in range(t.shape[1]) if t[e, b] == 2][: rp.cap[p]]
            return tgt, 0.0, vals
        monkeypatch.setattr(rp, "plan_target", target)
        job = rp.start_job(sync=True, prior_only=True)
        assert job.error is None, job.error
        assert job.cold_source == src and job.stage_mode == "torch"
        rows[src] = rp.apply_job(job)
        arenas[src] = rp.arenas
    a, b = rows["slab"], rows["file"]
    assert a["cold_source"] == "slab" and b["cold_source"] == "file"
    assert a["cold_bytes"] == b["cold_bytes"] == a["h2d_bytes"] > 0
    assert a["from_cold_slab"] == a["adds"] and b["from_cold_slab"] == 0
    assert "stage_s" in a
    for l in range(LAYERS):
        for p in P:
            assert torch.equal(arenas["slab"][l][p].codes, arenas["file"][l][p].codes)
            assert torch.equal(arenas["slab"][l][p].scales, arenas["file"][l][p].scales)


class _Corrupt:
    """A checkpoint reader whose bytes differ from kt's (stands in for a kt layout change)."""

    def __init__(self, inner):
        self.inner = inner

    def blocks_np(self, l, e, p, blks):
        c, s = self.inner.blocks_np(l, e, p, blks)
        c = c.copy(); c[0, 3, 5] ^= 0x10
        return c, s

    def blocks(self, l, e, p, blks):
        return self.inner.blocks(l, e, p, blks)


def test_self_check_mismatch_falls_back_to_file(kt_setup, caplog):
    with caplog.at_level(logging.INFO, logger=tr.__name__):
        rp = make_replanner(kt_setup, reader=_Corrupt(tr.BlockReader(kt_setup.ckpt)))
    assert rp.cold_source == "file" and rp.cold_reader is None
    assert "self-check" in rp.cold_source_reason
    assert any(r.levelno == logging.ERROR and "self-check" in r.getMessage() for r in caplog.records)
    job = _job(rp, with_warm=False)
    rp._stage_light(job)
    assert job.n_from_slab == 0


def test_self_check_mismatch_is_a_strict_failure(kt_setup):
    stops = []
    rp = make_replanner(kt_setup, settings=S(STRICT=1), reader=_Corrupt(tr.BlockReader(kt_setup.ckpt)),
                        on_fatal=stops.append)
    assert stops and "self-check" in stops[0]
    assert rp.cold_source == "file"


class _NoSlabs:
    """A cold backend proxy without the slab accessor (an older backend / a kt class without slabs)."""

    def __init__(self, inner):
        self._inner = inner

    def replan_handles(self, l, proj):
        return self._inner.replan_handles(l, proj)

    def replan_thr_floor(self, l, eps):
        return self._inner.replan_thr_floor(l, eps)


def test_forced_slab_unavailable_fails_at_start_up(kt_setup):
    with pytest.raises(RuntimeError, match="COLD_SOURCE=slab"):
        make_replanner(kt_setup, settings=S(COLD_SOURCE="slab"), cold=_NoSlabs(kt_setup.cold))
    with pytest.raises(RuntimeError, match="self-check"):
        make_replanner(kt_setup, settings=S(COLD_SOURCE="slab"), reader=_Corrupt(tr.BlockReader(kt_setup.ckpt)))


def test_auto_without_slab_uses_file_with_reason(kt_setup, caplog):
    with caplog.at_level(logging.INFO, logger=tr.__name__):
        rp = make_replanner(kt_setup, cold=_NoSlabs(kt_setup.cold))
    assert rp.cold_source == "file" and "replan_cold_slabs" in rp.cold_source_reason
    assert [m for m in caplog.messages if "cold source" in m] == [
        f"[prism] turn re-plan cold source: checkpoint ({rp.cold_source_reason})"]
    rp2 = make_replanner(kt_setup, settings=S(COLD_SOURCE="file"))
    assert rp2.cold_source == "file" and rp2.cold_reader is None and "=file" in rp2.cold_source_reason


# ── reset (turn_replan.reset) with the slab source ─────────────────────────
def _rp_cold_blocks(rp, l, p):
    t = rp.base_tier[p][l]
    return [(e, b) for e in range(E) for b in range(t.shape[1]) if t[e, b] == 2]


def _set_target(rp, monkeypatch, pick):
    """The planner's target := pick(cold blocks of (l, p)) for every (l, p)."""
    def target(f, rp=rp):
        vals = {p: np.ones((LAYERS, E, K[p] // 32)) for p in P}
        return ({(l, p): pick(_rp_cold_blocks(rp, l, p))[: rp.cap[p]] for l in range(LAYERS) for p in P}, 0.0, vals)
    monkeypatch.setattr(rp, "plan_target", target)


def _fill_and_mark(rp, monkeypatch, pick):
    """_initial_fill (start_job + apply + mark_load_state) toward pick(cold blocks of (l, p))."""
    _set_target(rp, monkeypatch, pick)
    rp._initial_fill()
    assert rp.load_fill == "ok" and rp._load_content is not None


def _arena_bytes(rp):
    return {(l, p): tuple(getattr(rp.arenas[l][p], f).clone() for f in ("codes", "scales", "row_off", "k_index"))
            for l in range(LAYERS) for p in P}


@pytest.mark.parametrize("src", ["slab", "file"])
def test_reset_restores_load_state_from_the_cold_source(kt_setup, monkeypatch, src):
    """Load fill = the even cold blocks; a job then moves to the odd ones; reset() must bring the even ones back
    (all cold: every add of the restore reads the selected source) and equal a fresh re-planner bit for bit."""
    fresh = make_replanner(kt_setup, settings=S(COLD_SOURCE=src))
    _fill_and_mark(fresh, monkeypatch, lambda eb: eb[0::2])
    want = _arena_bytes(fresh)

    rp = make_replanner(kt_setup, settings=S(COLD_SOURCE=src))
    assert rp.cold_source == src
    _fill_and_mark(rp, monkeypatch, lambda eb: eb[0::2])
    # a later "turn" replaces the whole fill by the odd cold blocks (explicit job: a solved job keeps resident
    # blocks while they fit, so it would not remove the fill's)
    job = tr.Job(seq=rp._seq + 1, t_start=0.0, cold_source=rp.cold_source)
    rp._seq += 1
    nstage = {p: 0 for p in P}
    for l in range(LAYERS):
        for p in P:
            tgt = _rp_cold_blocks(rp, l, p)[1::2][: rp.cap[p]]
            cur = set(rp.arenas[l][p].content)
            job.target[(l, p)] = tgt
            job.removes[(l, p)] = sorted(cur - set(tgt))
            job.adds[(l, p)] = [(e, b, nstage[p] + i) for i, (e, b) in enumerate(sorted(set(tgt) - cur))]
            nstage[p] += len(job.adds[(l, p)])
    job.staged = rp._staging_views(nstage, False)
    rp._stage_torch(job)
    row = rp.apply_job(job)
    assert row["adds"] > 0 and row["removes"] > 0 and row["cold_source"] == src
    assert all(not set(rp._load_content[k]) & set(rp.arenas[k[0]][k[1]].content) for k in want)

    info = rp.reset()
    assert info["kind"] == "reset" and info["adds"] > 0
    assert info["cold_source"] == src and rp.status()["cold_source"] == src
    assert info["cold_bytes"] == info["h2d_bytes"] > 0          # every restored block is a cold-tier block
    assert info["from_cold_slab"] == (info["adds"] if src == "slab" else 0)
    got = _arena_bytes(rp)
    for k in want:
        for a, b, f in zip(want[k], got[k], ("codes", "scales", "row_off", "k_index")):
            assert torch.equal(a, b), (k, f)


# ── configuration ──────────────────────────────────────────────────────────
def test_cold_source_setting():
    assert ReplanSettings().cold_source == "auto" == ReplanSettings.from_env({}).cold_source
    for v in ("auto", "slab", "file", "SLAB"):
        assert S(COLD_SOURCE=v).cold_source == v.lower()
    with pytest.raises(ValueError, match="COLD_SOURCE"):
        S(COLD_SOURCE="disk")


def test_turn_replan_reads_no_environment_for_the_cold_source():
    import re
    from pathlib import Path

    for mod in (tr, csr):
        src = Path(mod.__file__).read_text()
        assert not re.search(r"\benviron\b|\bgetenv\b", src), mod.__name__
