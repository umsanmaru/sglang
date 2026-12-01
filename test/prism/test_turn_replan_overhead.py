"""turn_replan overhead controls -- CPU unit tests (no kernels).

* ReplanOpts: every control defaults off; env parsing.
* Evidence gate (MIN_DECODE_TOKENS): a 3-token warm-up starts no job, the evidence carries over.
* Load-time fill (FILL_AT_LOAD): the prior-only fill runs at registration of the last layer.
* Light staging (STAGE_LIGHT): pread + numpy reader == the mmap/torch reader byte for byte (real
  safetensors layout), and a light-staged job stages the same bytes as the default path.
* Benefit gate (GATE=skip|shrink): region objective vs the solver; skip at a prohibitive cost, identical
  to off at zero cost; shrink keeps only regions that pay for their bytes; a skipped job moves nothing.
* layout_plan: the index plan shared by the sync and the async apply reproduces the sync layout.
"""
from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_turn_replan as base
from sglang.srt.layers.moe.prism import turn_replan as tr

L, E, TOPK, H, I, P, N = base.L, base.E, base.TOPK, base.H, base.I, base.P, base.N

_ENVS = ("STAGE_LIGHT", "STAGE_CPUS", "STAGE_NICE", "MIN_DECODE_TOKENS", "FILL_AT_LOAD", "ASYNC_APPLY", "GATE",
         "APPLY_COST", "GATE_HORIZON", "GATE_HORIZON_INIT", "BACKOFF")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in _ENVS:
        monkeypatch.delenv(f"SGLANG_PRISM_REPLAN_{k}", raising=False)


def _recorder(dec_tokens, pf_tokens=0, seed=0):
    """route [L, E] with dec_tokens decode tokens (TOPK picks each), skewed to a few experts."""
    rng = np.random.default_rng(seed)
    r = np.zeros((L, E), np.int64); q = np.zeros((L, E), np.int64)
    for l in range(L):
        for _ in range(dec_tokens):
            r[l, rng.choice(E, TOPK, replace=False, p=np.r_[[0.4, 0.3], np.full(E - 2, 0.3 / (E - 2))])] += 1
        for _ in range(pf_tokens):
            q[l, rng.choice(E, TOPK, replace=False)] += 1
    return SimpleNamespace(route=torch.as_tensor(r), route_prefill=torch.as_tensor(q))


# ── options ────────────────────────────────────────────────────────────────
def test_opts_default_off_and_parse():
    assert tr.ReplanOpts.from_env({}) == tr.ReplanOpts()
    o = tr.ReplanOpts.from_env({"SGLANG_PRISM_REPLAN_STAGE_LIGHT": "1", "SGLANG_PRISM_REPLAN_STAGE_CPUS": "92-93,95",
                                "SGLANG_PRISM_REPLAN_STAGE_NICE": "10", "SGLANG_PRISM_REPLAN_MIN_DECODE_TOKENS": "32",
                                "SGLANG_PRISM_REPLAN_FILL_AT_LOAD": "1", "SGLANG_PRISM_REPLAN_GATE": "shrink",
                                "SGLANG_PRISM_REPLAN_GATE_HORIZON": "next", "SGLANG_PRISM_REPLAN_BACKOFF": "1"})
    assert o.stage_light and o.stage_cpus == {92, 93, 95} and o.stage_nice == 10 and o.min_decode_tokens == 32
    assert o.fill_at_load and o.gate == "shrink" and o.horizon == "next" and o.backoff
    assert o.apply_cost == tr.APPLY_COST_SYNC
    assert tr.ReplanOpts.from_env({"SGLANG_PRISM_REPLAN_ASYNC_APPLY": "1"}).apply_cost == tr.APPLY_COST_ASYNC
    assert tr.ReplanOpts.from_env({"SGLANG_PRISM_REPLAN_APPLY_COST": "0.1,0.2"}).apply_cost == (0.1, 0.2)
    with pytest.raises(ValueError):
        tr.ReplanOpts.from_env({"SGLANG_PRISM_REPLAN_GATE": "maybe"})
    assert tr.parse_cpus("") is None and tr.parse_cpus("3") == {3}


def test_default_log_row_unchanged(tmp_path):
    """With every control off the stats row has exactly the old keys."""
    rp, _, _ = base._replanner(tmp_path)
    row = rp.apply_job(rp.start_job(sync=True, prior_only=True))
    assert set(row) == {"seq", "tokens", "adds", "removes", "h2d_bytes", "resident_bytes", "pred_lat_us", "solve_s",
                        "stage_s", "apply_s", "apply_steps", "max_step_stall_s", "wait_s", "pending_bytes",
                        "from_warm_store", "skips", "error", "t"}


# ── evidence gate ──────────────────────────────────────────────────────────
def test_evidence_gate_defers_warmup_and_carries_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_MIN_DECODE_TOKENS", "32")
    rp, _, _ = base._replanner(tmp_path)
    rp.apply_job(rp.start_job(sync=True, prior_only=True))          # load-time fill
    seq0 = rp._seq
    rp.recorder = _recorder(3, pf_tokens=50)                         # warm-up: 3 decode tokens
    assert rp.start_job(sync=True) is None
    assert rp._seq == seq0 and rp.n_deferred == 1 and rp._last_prefill is None   # evidence kept
    rp.recorder = _recorder(53, pf_tokens=80, seed=1)                # turn 0 decoded 50 more
    job = rp.start_job(sync=True)
    assert job is not None and job.error is None and job.tokens == 53
    rp.apply_job(job)
    rp.recorder = _recorder(60, pf_tokens=90, seed=2)                # only 7 new decode tokens
    assert rp.start_job(sync=True) is None


def test_evidence_gate_off_by_default(tmp_path):
    rp, _, _ = base._replanner(tmp_path)
    rp.apply_job(rp.start_job(sync=True, prior_only=True))
    rp.recorder = _recorder(3)
    assert rp.start_job(sync=True) is not None


# ── load-time fill ─────────────────────────────────────────────────────────
def test_fill_at_load_runs_at_last_layer_registration(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_FILL_AT_LOAD", "1")
    rp, _, _ = base._replanner(tmp_path)
    assert not rp._initialized
    calls = []
    monkeypatch.setattr(rp, "_initial_fill", lambda: calls.append(len(rp.arenas)) or setattr(rp, "_initialized", True))
    # what register_layer does at its end, layer by layer (the CPU fixture builds the arenas itself)
    arenas = dict(rp.arenas)
    rp.arenas.clear()
    for l in range(L):
        rp.arenas[l] = arenas[l]
        if rp.opts.fill_at_load and rp.enabled and not rp._initialized and len(rp.arenas) >= rp.L:
            rp._initial_fill()
    assert calls == [L]
    rp.turn_enabled = False
    rp.on_prefill_end()                       # the first prefill no longer fills (already initialized)
    assert calls == [L]


def test_fill_at_load_hook_in_register_layer_source():
    import inspect
    src = inspect.getsource(tr.TurnReplanner.register_layer)
    assert "fill_at_load" in src and "_initial_fill" in src


# ── light staging ──────────────────────────────────────────────────────────
def _write_ckpt(tmp_path, layers=1, experts=2, scale_dtype="U8"):
    """Tiny DeepSeek-V4-named safetensors checkpoint: codes [N, K/2] u8, scales [N, K/32]."""
    g = np.random.default_rng(7)
    names, blobs = {}, []
    off = 0
    hdr = {}
    for l in range(layers):
        for e in range(experts):
            for p, w in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
                n, k = N[p], base.K[p]
                c = g.integers(0, 255, (n, k // 2), dtype=np.uint8)
                if scale_dtype == "U8":
                    s = g.integers(100, 140, (n, k // 32), dtype=np.uint8); sdt = "U8"
                else:
                    s = np.ldexp(1.0, g.integers(-3, 3, (n, k // 32))).astype(np.float32); sdt = "F32"
                for kind, arr, dt in (("weight", c, "U8"), ("scale", s, sdt)):
                    name = f"layers.{l}.ffn.experts.{e}.{w}.{kind}"
                    b = arr.tobytes()
                    hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
                    blobs.append(b); off += len(b); names[name] = "model-00001.safetensors"
    h = json.dumps(hdr).encode()
    with open(tmp_path / "model-00001.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(h))); fh.write(h)
        for b in blobs:
            fh.write(b)
    with open(tmp_path / "model.safetensors.index.json", "w") as fh:
        json.dump({"weight_map": names}, fh)
    return str(tmp_path)


@pytest.mark.parametrize("blks", [[0], [1, 3], [3, 0, 2]])
def test_light_reader_matches_mmap_reader(tmp_path, blks):
    r = tr.BlockReader(_write_ckpt(tmp_path))
    for p in P:
        bl = [b for b in blks if b < base.K[p] // 32]
        c0, s0 = r.blocks(0, 1, p, bl)
        c1, s1 = r.blocks_np(0, 1, p, bl)
        assert np.array_equal(c0.numpy(), c1) and np.array_equal(s0.numpy(), s1)
        r.prefetch(0, 1, p)                      # advisory only, must not raise


def test_light_reader_falls_back_on_fp32_scales(tmp_path):
    r = tr.BlockReader(_write_ckpt(tmp_path, scale_dtype="F32"))
    assert r.blocks_np(0, 0, "gate", [0]) is None


class _NpReader(base.FakeReader):
    def blocks_np(self, l, e, p, blks):
        c, s = self.blocks(l, e, p, blks)
        return c.numpy(), s.numpy()


def test_light_staging_equals_default(tmp_path, monkeypatch):
    def staged(light):
        if light:
            monkeypatch.setenv("SGLANG_PRISM_REPLAN_STAGE_LIGHT", "1")
        else:
            monkeypatch.delenv("SGLANG_PRISM_REPLAN_STAGE_LIGHT", raising=False)
        rp, _, _ = base._replanner(tmp_path)
        rp.reader = _NpReader()
        g = torch.Generator().manual_seed(3)
        for l in range(L):
            rp._warm_store[l] = {}
            for p in P:
                rows = int(rp.handles[l].warm_index[p][0][-1])
                rp._warm_store[l][p] = (torch.randint(0, 255, (rows // 2, N[p]), generator=g, dtype=torch.uint8),
                                        torch.randint(0, 255, (rows // 32, N[p]), generator=g, dtype=torch.uint8))
                for tier in (1, 2):
                    rp._block_rows(l, p, tier)
        rp.apply_job(rp.start_job(sync=True, prior_only=True))      # the fill is unbounded: never light
        rp.recorder = _recorder(200, seed=4)
        job = rp.start_job(sync=True)
        assert job.error is None, job.error
        return rp, job
    rp0, j0 = staged(False)
    rp1, j1 = staged(True)
    assert j1.stage_mode == "light" and j0.stage_mode == "torch"
    assert j0.adds == j1.adds and j0.n_from_warm == j1.n_from_warm
    for (l, p), lst in j0.adds.items():
        for e, b, j in lst:
            assert torch.equal(j0.staged[p][0][j], j1.staged[p][0][j])
            assert torch.equal(j0.staged[p][1][j], j1.staged[p][1][j])
    # the light views live inside the one persistent buffer
    base_ptr = rp1._stage_buf.data_ptr()
    for p in P:
        for t in j1.staged[p]:
            assert base_ptr <= t.data_ptr() < base_ptr + rp1._stage_buf.numel()
    r0, r1 = rp0.apply_job(j0), rp1.apply_job(j1)
    for l in range(L):
        for p in P:
            assert torch.equal(rp0.arenas[l][p].codes, rp1.arenas[l][p].codes)
    assert r1["stage_mode"] == "light" and "stage_mode" not in r0


# ── benefit gate ───────────────────────────────────────────────────────────
def test_region_objective_bounds_solver(tmp_path):
    """lat_r(h) = min over configs with hh <= h: at the solver's own picks it is <= their lat, monotone in h."""
    rp, _, f_old = base._replanner(tmp_path)
    s = rp.solver
    idx, lat = s.solve(f_old)
    sc = s.scale(f_old)
    h = s.hh[idx]
    v = s.region_lat(h, sc)
    assert v.sum() <= lat * (1 + 1e-9)
    assert np.all(s.region_lat(h + 32, sc) <= v + 1e-9)
    assert np.allclose(s.region_lat(np.zeros(s.R, np.int64), sc), s.region_lat(np.full(s.R, -5), sc))


def _gated_job(tmp_path, monkeypatch, gate, cost):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_GATE", gate)
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_APPLY_COST", cost)
    rp, tables, _ = base._replanner(tmp_path)
    rp.apply_job(rp.start_job(sync=True, prior_only=True))
    rp.recorder = _recorder(300, seed=5)
    before = {k: list(a.content) for k, a in ((((l, p)), rp.arenas[l][p]) for l in range(L) for p in P)}
    return rp, rp.start_job(sync=True), before


def test_gate_skip_at_prohibitive_cost(tmp_path, monkeypatch):
    rp, job, before = _gated_job(tmp_path, monkeypatch, "skip", "1e9,0")
    assert job.skipped and job.gate["run"] is False and job.gate["gain_us_per_tok"] > 0
    assert all(not v for v in job.adds.values()) and all(not v for v in job.removes.values())
    rp._job = job; rp._initialized = True
    rp.on_decode_step()                                  # finishes without moving anything
    assert rp._job is None and rp.stats[-1]["mode"] == "skipped" and rp.stats[-1]["h2d_bytes"] == 0
    assert {k: list(a.content) for k, a in (((l, p), rp.arenas[l][p]) for l in range(L) for p in P)} == before


def test_gate_free_cost_equals_off(tmp_path, monkeypatch):
    rp, job, _ = _gated_job(tmp_path, monkeypatch, "skip", "0,0")
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_GATE", "off")
    rp2, job2, _ = _gated_job(tmp_path, monkeypatch, "off", "0,0")
    assert not job.skipped and job.gate["run"] and job2.gate is None
    assert job.adds == job2.adds and job.target == job2.target


def test_gate_shrink_keeps_paying_regions(tmp_path, monkeypatch):
    rp0, job0, _ = _gated_job(tmp_path, monkeypatch, "off", "0,0")
    full = sum(len(v) for v in job0.adds.values())
    # per-GB cost chosen so that some regions pay and some do not
    rp, job, before = _gated_job(tmp_path, monkeypatch, "shrink", "0,1e-6")
    g = job.gate
    n = sum(len(v) for v in job.adds.values())
    if g["run"]:
        assert 0 < n <= full
        for (l, p), lst in job.adds.items():
            assert set((e, b) for e, b, _ in lst) <= set(job.target[(l, p)])
            assert len(job.target[(l, p)]) <= rp.cap[p]
    else:
        assert n == 0
    # a cost no region can pay -> nothing
    rp2, job2, _ = _gated_job(tmp_path, monkeypatch, "shrink", "0,1e12")
    assert job2.skipped and sum(len(v) for v in job2.adds.values()) == 0


def test_backoff_after_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_BACKOFF", "1")
    rp, job, _ = _gated_job(tmp_path, monkeypatch, "skip", "1e9,0")
    rp._job = job; rp._initialized = True
    rp.on_decode_step()
    assert rp._min_tokens_now == int(rp._tok_ema * 2)
    rp.recorder = _recorder(310, seed=6)                 # +10 tokens: deferred by the backoff
    assert rp.start_job(sync=True) is None


# ── layout plan (shared by the sync and the async apply) ───────────────────
def test_layout_plan_reproduces_sync_layout(tmp_path):
    rp, _, _ = base._replanner(tmp_path)
    rp.apply_job(rp.start_job(sync=True, prior_only=True))
    rp.recorder = _recorder(250, seed=8)
    job = rp.start_job(sync=True)
    plans = {}
    for (l, p) in job.target:
        a = rp.arenas[l][p]
        pl = rp.layout_plan(job, l, p)
        if pl is None:
            continue
        old_codes = a.codes.view(a.cap, tr.CODE_ROWS, a.n).clone()
        # build the expected new arena from the plan alone (what the side stream does)
        exp = torch.zeros_like(old_codes)
        exp[torch.as_tensor(pl["dst_old"])] = old_codes[torch.as_tensor(pl["src_old"])]
        if pl["dst_new"].size:
            exp[torch.as_tensor(pl["dst_new"])] = job.staged[p][0][torch.as_tensor(pl["jn"])]
        plans[(l, p)] = (pl, exp)
    rp.apply_job(job)
    assert plans
    for (l, p), (pl, exp) in plans.items():
        a = rp.arenas[l][p]
        n = pl["n"]
        assert torch.equal(a.codes.view(a.cap, tr.CODE_ROWS, a.n)[:n], exp[:n])
        assert np.array_equal(a.row_off.numpy(), pl["ro"])
        assert np.array_equal(a.k_index[: n * 32].to(torch.int32).numpy(), pl["ki"])
        assert a.content == pl["tgt"]
