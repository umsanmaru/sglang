"""route_stats.RouteRecorder, mask_stats SURV export and route_analysis — CPU only."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest
import torch

from sglang.srt.layers.moe.prism import route_analysis as ra
from sglang.srt.layers.moe.prism.mask_stats import MaskStats
from sglang.srt.layers.moe.prism.route_stats import RouteRecorder
from sglang.srt.layers.moe.prism.runtime.config import PrismEnvConfig

from test_mask_stats import E, H, I, L, TOPK, make_calib, make_plan  # noqa: E402


def _ids(g, k, e):
    return torch.randperm(e, generator=g)[:k].reshape(1, k)


# ── RouteRecorder ───────────────────────────────────────────────────────────
def test_recorder_counts_trace_and_flush(tmp_path):
    NL, NE, K, CAP, T = 3, 16, 4, 5, 12
    out = tmp_path / "route.pt"
    rec = RouteRecorder(NL, NE, K, "cpu", str(out), trace_tokens=CAP)
    for l in range(NL):
        rec.register_layer(l)
    g = torch.Generator().manual_seed(0)
    # capture warm-up junk (graph path) — must be dropped by the first prefill
    for l in range(NL):
        rec.observe(l, _ids(g, K, NE), graph_flow=True)
    # first prefill: arms (zeroes), writes nothing
    rec.observe(0, torch.zeros(7, K, dtype=torch.int64), graph_flow=False)
    assert not out.exists() and int(rec.route.sum()) == 0
    # later layers of the prefill do nothing
    rec.observe(1, torch.zeros(7, K, dtype=torch.int64), graph_flow=False)
    ref = torch.zeros(NL, NE, dtype=torch.int64)
    toks = []
    for _ in range(T):
        row = []
        for l in range(NL):
            ids = _ids(g, K, NE)
            rec.observe(l, ids, graph_flow=True)
            ref[l].index_add_(0, ids[0], torch.ones(K, dtype=torch.int64))
            row.append(ids[0])
        toks.append(torch.stack(row))
    assert torch.equal(rec.route, ref)
    snap = rec.snapshot()
    assert snap["tokens"] == T and snap["trace_written"] == T
    want = torch.stack(toks[-CAP:]).to(torch.int16)            # ring keeps the newest, oldest first
    assert torch.equal(snap["trace"], want)
    # next prefill flushes to disk
    rec.observe(0, torch.zeros(3, K, dtype=torch.int64), graph_flow=False)
    # arming zeroes before counting, so prefill chunk 1 (7 rows) is kept; chunk 2 has 3 rows
    assert int(rec.route_prefill[0, 0]) == 10 * K and int(rec.route_prefill[1, 0]) == 7 * K
    blob = torch.load(out, weights_only=False)
    # the flush runs before chunk 2 is counted
    assert int(blob["route_prefill"][0, 0]) == 7 * K and int(blob["route_prefill"][1, 0]) == 7 * K
    assert torch.equal(blob["route"], ref) and blob["tokens"] == T
    assert blob["layers"] == [0, 1, 2]


def _armed_recorder(nl, ne, k, **kw):
    rec = RouteRecorder(nl, ne, k, "cpu", None, **kw)
    for l in range(nl):
        rec.register_layer(l)
    rec.observe(0, torch.zeros(3, k, dtype=torch.int64), graph_flow=False)   # arms, counts nothing
    rec.route_prefill.zero_()
    return rec


@pytest.mark.parametrize("bs,real", [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 3), (4, 4)])
def test_recorder_counts_only_real_rows_of_a_padded_batch(bs, real):
    """A batch of `real` requests replays the bs graph; padded rows carry valid-looking ids."""
    NL, NE, K, T = 2, 16, 4, 5
    rec = _armed_recorder(NL, NE, K, max_rows=4 * K)
    bound = torch.zeros(1, dtype=torch.int32)                 # sglang's static non-padded buffer
    g = torch.Generator().manual_seed(bs * 10 + real)
    ref = torch.zeros(NL, NE, dtype=torch.int64)
    for _ in range(T):
        bound.fill_(real)                                     # rewritten before every replay
        for l in range(NL):
            ids = torch.stack([torch.randperm(NE, generator=g)[:K] for _ in range(bs)])
            rec.observe(l, ids, graph_flow=True, num_real=bound)
            ref[l].index_add_(0, ids[:real].reshape(-1), torch.ones(real * K, dtype=torch.int64))
    assert torch.equal(rec.route, ref)
    assert rec.snapshot()["tokens"] == T * real


def test_recorder_bound_is_read_at_call_time():
    """The same buffer object serves batches of different real size (graph replay behaviour)."""
    NL, NE, K = 1, 8, 2
    rec = _armed_recorder(NL, NE, K, max_rows=4 * K)
    bound = torch.zeros(1, dtype=torch.int32)
    ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])
    for real in (4, 3, 1):
        bound.fill_(real)
        rec.observe(0, ids, graph_flow=True, num_real=bound)
    assert rec.route[0].tolist() == [3, 3, 2, 2, 2, 2, 1, 1]
    assert rec.snapshot()["tokens"] == 8


def test_recorder_skips_rows_masked_to_minus_one():
    """The router may mark padded rows with -1 instead of leaving ids in them."""
    NL, NE, K = 1, 8, 2
    rec = _armed_recorder(NL, NE, K, max_rows=4 * K)
    ids = torch.tensor([[0, 1], [2, 3], [-1, -1], [-1, -1]])
    rec.observe(0, ids, graph_flow=True)                      # no bound given
    rec.observe(0, ids, graph_flow=True, num_real=torch.tensor([2]))
    assert rec.route[0].tolist() == [2, 2, 2, 2, 0, 0, 0, 0]
    assert rec.snapshot()["tokens"] == 4
    # prefill counts follow the same rule
    rec.observe(0, torch.tensor([[0, 1], [-1, -1], [5, 5]]), graph_flow=False)
    assert rec.route_prefill[0].tolist() == [1, 1, 0, 0, 0, 2, 0, 0]


def test_recorder_grows_row_buffer_outside_capture():
    NL, NE, K = 1, 8, 2
    rec = _armed_recorder(NL, NE, K, max_rows=2 * K)          # sized for 2 rows
    ids = torch.tensor([[0, 1], [2, 3], [4, 5]])
    rec.observe(0, ids, graph_flow=True, num_real=torch.tensor([3]))
    assert int(rec.route.sum()) == 6


def test_recorder_eager_decode_and_no_trace(tmp_path):
    rec = RouteRecorder(2, 8, 2, "cpu", None, trace_tokens=0)
    rec.register_layer(0)
    rec.register_layer(1)
    assert rec.is_decode(1, False) and not rec.is_decode(2, False) and rec.is_decode(4, True)
    rec.observe(1, torch.tensor([[3, 5]]), graph_flow=False)   # eager m=1 counts as decode
    assert int(rec.route[1, 3]) == 1 and rec.trace is None
    snap = rec.snapshot()
    assert snap["trace"] is None


def test_env_config_route_stats():
    cfg = PrismEnvConfig({})
    assert cfg.route_stats_path is None and cfg.mask_stats_surv_path is None
    assert cfg.route_stats_trace == 0
    cfg = PrismEnvConfig({"SGLANG_PRISM_ROUTE_STATS": "/x.pt", "SGLANG_PRISM_ROUTE_STATS_TRACE": "0",
                          "SGLANG_PRISM_MASK_STATS_SURV": "/s.pt"})
    assert cfg.route_stats_path == "/x.pt" and cfg.route_stats_trace == 0
    assert cfg.mask_stats_surv_path == "/s.pt"


# ── MaskStats SURV ──────────────────────────────────────────────────────────
def test_mask_stats_surv_matches_tier_counts(tmp_path):
    plan = make_plan()
    calib, _ = make_calib(tmp_path)
    surv_path = tmp_path / "surv.pt"
    ms = MaskStats(plan, calib, str(tmp_path / "ms.json"), every=1000,
                   surv_path=str(surv_path))
    for l in range(L):
        ms.register_layer(l)
    g = torch.Generator().manual_seed(1)
    NTOK = 9
    for _ in range(NTOK):
        for l in range(L):
            ids = torch.randperm(E, generator=g)[:TOPK].reshape(1, TOPK)
            w = torch.rand(1, TOPK, generator=g) + 0.1
            ms.observe_gateup(l, torch.randn(1, H, generator=g), ids, w)
            ms.observe_down(l, torch.randn(1, TOPK, I, generator=g), ids, w)
    assert not ms.disabled
    ms.dump()
    blob = torch.load(surv_path, weights_only=False)
    route = blob["route"]
    assert route.shape == (L, E) and torch.all(route.sum(1) == NTOK * TOPK)
    for key, pi in (("g", 0), ("u", 1), ("d", 2)):
        s = blob[key]
        assert torch.all(s <= route[:, :, None])
        # per-layer survival total == MaskStats keep total over all tiers
        assert torch.equal(s.sum((1, 2)), ms.keep[:, pi].sum(1))
    assert blob["meta"]["decode_tokens"] == NTOK


# ── route_analysis ──────────────────────────────────────────────────────────
def test_plan_tier_rows_and_traffic():
    plan = make_plan()
    tr = ra.plan_tier_rows(plan)
    # make_plan: gate/up hot 8, warm 16, cold H-24 ; down warm 8, cold I-8
    assert tr.rows[0, 0, 0, 0] == 8 and tr.rows[1, 0, 0, 0] == 16 and tr.rows[2, 0, 0, 0] == H - 24
    assert tr.rows[0, 2].sum() == 0 and tr.rows[1, 2, 0, 0] == 8
    freq = np.full((L, E), TOPK / E)
    rep = ra.tier_traffic(tr, freq)
    total = L * TOPK * (2 * H + I)
    assert rep["hot"]["rows"] + rep["warm"]["rows"] + rep["cold"]["rows"] == pytest.approx(total)
    assert rep["hot"]["row_share"] == pytest.approx(L * TOPK * 16 / total)
    half = ra.tier_traffic(tr, freq, keep=np.array([0.5, 0.5, 0.5]))
    assert half["host_live_bytes"] == pytest.approx(0.5 * rep["host_live_bytes"])
    assert half["hot"]["live_bytes"] == pytest.approx(rep["hot"]["live_bytes"])


def _write_db(path, q_val, freq):
    con = sqlite3.connect(path)
    con.execute("create table sparsity_profile (layer_id text, tensor_id text, column_probs blob,"
                " routing_freq real, num_samples integer)")
    for l in range(L):
        for e in range(E):
            for p, k in (("gate_proj", H // 2), ("up_proj", H // 2), ("down_proj", I // 2)):
                con.execute("insert into sparsity_profile values (?,?,?,?,?)",
                            (f"model.layers.{l}.ffn.experts.{e}.{p}", "weight",
                             np.full(k, q_val, np.float32).tobytes(), float(freq[l, e]),
                             int(freq[l, e] * 1000)))
    con.commit()
    con.close()


def test_db_roundtrip_and_to_surv(tmp_path):
    freq = np.random.default_rng(0).dirichlet(np.ones(E), size=L) * TOPK
    db = tmp_path / "s.db"
    _write_db(db, 0.25, freq)
    got = ra.load_sparsity_db(str(db), L, E)
    assert np.allclose(got["freq"], freq)
    assert got["q"][ra.Proj.DOWN].shape == (L, E, I // 2)
    route = np.random.default_rng(1).integers(0, 50, size=(L, E))
    surv = ra.route_to_surv(route, got["q"])
    assert np.array_equal(surv["route"], route)
    assert np.array_equal(surv["g"][:, :, 0], np.rint(0.25 * route).astype(np.int64))
    assert np.all(surv["d"] <= route[:, :, None])
    f = ra.route_freq(np.array([[2, 4, 0, 0]]), 2)
    assert np.allclose(f, [[2 / 3, 4 / 3, 0, 0]])


def test_recorder_numbered_snapshots(tmp_path):
    rec = RouteRecorder(1, 4, 1, "cpu", str(tmp_path / "r_{n}.pt"))
    rec.register_layer(0)
    pre = torch.zeros(2, 1, dtype=torch.int64)
    rec.observe(0, pre, graph_flow=False)          # arm
    for turn in range(3):
        rec.observe(0, torch.tensor([[turn]]), graph_flow=True)
        rec.observe(0, pre, graph_flow=False)
    files = sorted(tmp_path.glob("r_*.pt"))
    assert [f.name for f in files] == ["r_00001.pt", "r_00002.pt", "r_00003.pt"]
    last = torch.load(files[-1], weights_only=False)
    assert last["tokens"] == 3 and int(last["route_prefill"][0, 0]) == 2 * 3
