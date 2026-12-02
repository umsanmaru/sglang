"""Reset to the just-loaded state and the evidence gate -- CPU unit tests (no kernels).

* TurnReplanner.reset(): after jobs, deferrals and backoff, the delta tier (arena bytes, row_off / k_index,
  content), the poisoned score rows and every piece of job bookkeeping equal a freshly built re-planner after
  its load-time fill, and the same routing afterwards gives the same jobs; a second reset moves nothing; a job
  in flight (staging thread, default apply stopped between layers, staged but not applied) is dropped without
  a half-applied placement; reset before the fill; refused when re-plan was disabled by a failure; log row.
* LayerThresholdState.reset(): alpha, live tables (host floor), counters, window position, log = fresh.
* PrismRuntime.reset_state / prism_reset_state / Scheduler.prism_reset wiring (busy refusal).
* Evidence gate: MIN_EVIDENCE_TOKENS counts this turn's prefill weighted by W_PREFILL; a warm-up still starts
  nothing; MIN_DECODE_TOKENS is unchanged; the two are exclusive.
"""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_turn_replan as base
from sglang.srt.layers.moe.prism import turn_replan as tr
from sglang.srt.layers.moe.prism.route_stats import RouteRecorder

L, E, TOPK, P = base.L, base.E, base.TOPK, base.P
S = base.settings


# ── helpers ────────────────────────────────────────────────────────────────
def _route(rec, dec_tokens, pf_tokens=0, seed=0, hot=(0, 1)):
    """Add dec_tokens decode / pf_tokens prefill tokens (TOPK picks each) to a RouteRecorder."""
    rng = np.random.default_rng(seed)
    pr = np.full(E, 0.2 / (E - len(hot))); pr[list(hot)] = 0.8 / len(hot)
    for l in range(L):
        for _ in range(dec_tokens):
            rec.route[l, torch.as_tensor(rng.choice(E, TOPK, replace=False, p=pr))] += 1
        for _ in range(pf_tokens):
            rec.route_prefill[l, torch.as_tensor(rng.choice(E, TOPK, replace=False))] += 1


def _fresh(tmp_path, name, settings=None, **kw):
    d = tmp_path / name
    d.mkdir()
    rp, tables, f_old = base._replanner(d, settings=settings, **kw)
    rp.recorder = RouteRecorder(L, E, TOPK, "cpu", None)
    rp._initial_fill()
    assert rp.load_fill == "ok" and rp._load_content is not None
    return rp, tables


def _placement(rp, tables):
    """Everything the decode path reads from the re-planner: arena bytes, row_off / k_index, content,
    poison records, static score tables."""
    out = {}
    for l in range(L):
        for p in P:
            a = rp.arenas[l][p]
            out[(l, p, "arena")] = (a.codes.clone(), a.scales.clone(), a.row_off.clone(), a.k_index.clone())
            out[(l, p, "content")] = list(a.content)
            wa, ct = tables[l]
            out[(l, p, "tables")] = (wa[p].clone(), ct[p].clone())
    out["poison"] = {k: (v[0], v[1].copy()) for k, v in rp._poisoned.items()}
    return out


def _same_placement(a, b, other=False):
    """other: a and b come from two re-planners (the CPU fixture draws its score tables at random), so the
    tables and poison records are compared by where they are NaN / which blocks they hold, not by value."""
    assert a.keys() == b.keys()
    for k in a:
        if k == "poison":
            assert a[k].keys() == b[k].keys()
            for kk in a[k]:
                assert a[k][kk][0] == b[k][kk][0]
                assert other or np.array_equal(a[k][kk][1], b[k][kk][1], equal_nan=True)
        elif k[2] == "content":
            assert a[k] == b[k], k
        elif k[2] == "tables" and other:
            for x, y in zip(a[k], b[k]):
                assert torch.equal(torch.isnan(x), torch.isnan(y)), k
        else:
            for x, y in zip(a[k], b[k]):
                assert _teq(x, y), k


def _teq(x, y):
    """Bitwise tensor equality, NaN == NaN."""
    if x.dtype != y.dtype or x.shape != y.shape:
        return False
    if x.is_floating_point():
        return torch.equal(torch.isnan(x), torch.isnan(y)) and torch.equal(torch.nan_to_num(x), torch.nan_to_num(y))
    return torch.equal(x, y)


_BOOK = ("_seq", "_last_prefill", "_min_tokens_now", "_last_job_dtok", "_tok_ema", "_last_job_start_tok",
         "n_deferred", "_job", "_thread", "_in_prefill", "_ktmask_saved", "_stage_free", "_last_flip_ev")


def _book(rp):
    return {k: getattr(rp, k) for k in _BOOK} | {"_backoff_k": getattr(rp, "_backoff_k", 0),
                                                "_turn_pending": getattr(rp, "_turn_pending", False),
                                                "route": rp.recorder.route.clone(),
                                                "route_prefill": rp.recorder.route_prefill.clone()}


def _same_book(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], torch.Tensor):
            assert torch.equal(a[k], b[k]), k
        else:
            assert a[k] == b[k], (k, a[k], b[k])


def _drive(rp, seed):
    """A few turns: prefill + decode routing, job, apply.  Returns the job rows without timing fields."""
    rows = []
    for t in range(3):
        _route(rp.recorder, 40 + 10 * t, pf_tokens=30, seed=seed + t, hot=((t + 3) % E, (t + 5) % E))
        job = rp.start_job(sync=True)
        if job is None:
            rows.append(None)
            continue
        assert job.error is None, job.error
        row = rp.apply_job(job)
        rows.append({k: row[k] for k in ("seq", "tokens", "adds", "removes", "h2d_bytes", "resident_bytes")})
    return rows


# ── reset: state equality ──────────────────────────────────────────────────
@pytest.mark.parametrize("opts", [{}, {"MIN_DECODE_TOKENS": 16, "GATE": "skip", "BACKOFF": 1, "APPLY_COST": "0,0"},
                                  {"MIN_EVIDENCE_TOKENS": 64, "MAX_JOB_MB": 0.01}])
def test_reset_equals_fresh_load(tmp_path, opts):
    sett = S(**opts) if opts else None
    rp, tables = _fresh(tmp_path, "a", sett)
    fresh, ftables = _fresh(tmp_path, "b", sett)
    load = _placement(rp, tables)
    _same_placement(load, _placement(fresh, ftables), other=True)
    _drive(rp, seed=10)                                  # jobs move blocks, counters / EMA / deferrals change
    rp._turn_pending = True
    rp._backoff_k = 3
    assert any(_placement(rp, tables)[(l, p, "content")] != load[(l, p, "content")] for l in range(L) for p in P)
    info = rp.reset()
    assert info["kind"] == "reset" and info["adds"] + info["removes"] > 0
    _same_placement(_placement(rp, tables), load)
    _same_book(_book(rp), _book(fresh))
    # the same routing afterwards gives the same jobs (apart from timing)
    assert _drive(rp, seed=50) == _drive(fresh, seed=50)
    _same_placement(_placement(rp, tables), _placement(fresh, ftables), other=True)


def test_reset_twice_moves_nothing(tmp_path):
    rp, tables = _fresh(tmp_path, "a")
    _drive(rp, seed=1)
    first = rp.reset()
    load = _placement(rp, tables)
    calls = rp.reader.calls
    second = rp.reset()
    assert first["adds"] > 0
    assert (second["adds"], second["removes"], second["h2d_bytes"]) == (0, 0, 0) and rp.reader.calls == calls
    _same_placement(_placement(rp, tables), load)
    assert rp.n_resets == 2 and rp.status()["resets"] == 2


def test_reset_zeroes_arena_tails(tmp_path):
    """Slots past the content hold stale blocks after a shrink; reset zeroes them like a fresh arena."""
    rp, tables = _fresh(tmp_path, "a")
    for l in range(L):
        for p in P:
            a = rp.arenas[l][p]
            n = len(a.content)
            a.codes[n * tr.CODE_ROWS:] = 9; a.scales[n:] = 9; a.k_index[n * 32:] = torch.tensor(9, dtype=torch.uint16)
    rp.reset()
    fresh, ftables = _fresh(tmp_path, "b")
    _same_placement(_placement(rp, tables), _placement(fresh, ftables), other=True)


# ── reset: jobs in flight ──────────────────────────────────────────────────
class _SlowReader(base.FakeReader):
    def __init__(self, gate):
        super().__init__()
        self.gate = gate

    def blocks(self, l, e, p, blks):
        self.gate.wait(10)
        return super().blocks(l, e, p, blks)


def test_reset_waits_for_staging_thread_and_drops_job(tmp_path):
    rp, tables = _fresh(tmp_path, "a")
    load = _placement(rp, tables)
    gate = threading.Event()
    rp.reader = _SlowReader(gate)
    rp.reader.data = {}
    _route(rp.recorder, 200, pf_tokens=50, seed=3, hot=(6, 7))
    rp.on_prefill_start()
    rp.on_prefill_end()                                  # starts the job's thread
    rp.on_prefill_start()                                # a later prefill: staging pauses (_in_prefill)
    job = rp._job
    assert job is not None and not job.done.is_set()
    threading.Timer(0.3, gate.set).start()
    info = rp.reset()                                    # clears _in_prefill, joins the thread, drops the job
    assert info["dropped_job"]["seq"] == job.seq and info["dropped_job"]["state"] == "staging"
    assert job.done.is_set() and rp._job is None and not rp._in_prefill and rp._ktmask_saved is None
    _same_placement(_placement(rp, tables), load)
    assert int(rp.recorder.route.sum()) == 0 and int(rp.recorder.route_prefill.sum()) == 0


def test_reset_after_partial_default_apply(tmp_path):
    """Default apply, one layer per step: reset after the first layer switched -> load-time placement."""
    rp, tables = _fresh(tmp_path, "a", S(LAYERS_PER_STEP=1))
    load = _placement(rp, tables)
    _route(rp.recorder, 300, pf_tokens=20, seed=4, hot=(6, 7))
    rp.on_prefill_end()
    rp._job.done.wait(10)
    rp._thread.join()
    rp.on_decode_step()                                  # layer 0 switched
    job = rp._job
    assert job is not None and job.pending and len(job.pending) == L - 1
    assert any(rp.arenas[0][p].content != load[(0, p, "content")] for p in P)
    info = rp.reset()
    assert info["dropped_job"]["state"] == "partially_applied" and info["dropped_job"]["layers_left"] == L - 1
    _same_placement(_placement(rp, tables), load)
    rp.on_decode_step()                                  # nothing left to apply
    assert rp._job is None


def test_reset_drops_staged_unapplied_and_pending_turn(tmp_path):
    rp, tables = _fresh(tmp_path, "a")
    load = _placement(rp, tables)
    _route(rp.recorder, 100, seed=5, hot=(4, 5))
    job = rp.start_job(sync=True)
    rp._job = job
    rp.on_prefill_end()                                  # a turn boundary while the job is in flight
    assert rp._turn_pending
    info = rp.reset()
    assert info["dropped_job"]["state"] == "staged" and not rp._turn_pending
    _same_placement(_placement(rp, tables), load)


# ── reset: edge cases ──────────────────────────────────────────────────────
def test_reset_before_load_fill(tmp_path):
    rp, tables, _ = base._replanner(tmp_path)
    rp.recorder = RouteRecorder(L, E, TOPK, "cpu", None)
    _route(rp.recorder, 5, 5)
    info = rp.reset()
    assert info["adds"] == 0 and not rp._initialized and rp._load_content is None
    assert int(rp.recorder.route.sum()) == 0
    rp.on_prefill_end()                                  # the fill still happens at the first prefill
    assert rp.load_fill == "ok"


def test_reset_after_failed_fill_is_empty(tmp_path, monkeypatch):
    rp, tables, _ = base._replanner(tmp_path)
    rp.recorder = RouteRecorder(L, E, TOPK, "cpu", None)
    real = rp.plan_target
    monkeypatch.setattr(rp, "plan_target", lambda f: (_ for _ in ()).throw(ValueError("bad asset")))
    rp._initial_fill()
    assert rp.load_fill == "failed" and rp.enabled
    monkeypatch.setattr(rp, "plan_target", real)
    _route(rp.recorder, 100, seed=6)
    rp.apply_job(rp.start_job(sync=True))
    assert any(a.content for ar in rp.arenas.values() for a in ar.values())
    rp.reset()
    assert not any(a.content for ar in rp.arenas.values() for a in ar.values())
    assert not rp._poisoned


def test_reset_refused_when_disabled_by_failure(tmp_path):
    rp, tables = _fresh(tmp_path, "a")
    rp._fail("decode step hook", ValueError("boom"))
    with pytest.raises(RuntimeError, match="disabled"):
        rp.reset()


def test_reset_staging_failure_reported(tmp_path, monkeypatch):
    rp, tables = _fresh(tmp_path, "a")
    _drive(rp, seed=7)
    before = _placement(rp, tables)
    monkeypatch.setattr(rp.reader, "blocks", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(RuntimeError, match="staging"):
        rp.reset()
    _same_placement(_placement(rp, tables), before)       # nothing applied
    assert rp.jobs_failed == 1 and "disk" in rp.last_error


def test_reset_log_rows(tmp_path):
    log = tmp_path / "replan.jsonl"
    rp, tables = _fresh(tmp_path, "a")
    rp.log_path = str(log)
    _drive(rp, seed=8)
    applied = rp.jobs_applied
    rp.reset()
    assert rp.jobs_applied == applied                     # the restore is not counted as a job
    _drive(rp, seed=9)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    kinds = [r.get("kind") for r in rows]
    assert kinds.count("reset") == 1
    i = kinds.index("reset")
    assert all("reset_epoch" not in r for r in rows[:i]) and all(r["reset_epoch"] == 1 for r in rows[i + 1:])
    assert rows[i]["decode_tokens_cleared"] > 0 and rows[i]["epoch"] == 1
    assert rows[i + 1]["seq"] == rp._seq_at_load + 1      # the job counter restarted


# ── threshold controller ───────────────────────────────────────────────────
@pytest.fixture
def no_pin(monkeypatch):
    """LayerThresholdState pins its host buffers; CPU-only torch cannot."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self.clone())


@pytest.mark.parametrize("floor", [0.0, tr.THR_FLOOR])
def test_threshold_state_reset_equals_fresh(no_pin, floor):
    from sglang.srt.layers.moe.prism.plan import Proj
    from sglang.srt.layers.moe.prism.thr_ctrl import LayerThresholdState

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(1)
    calib = {p: torch.rand(E, 21, generator=g) * (torch.rand(E, 21, generator=g) > 0.3) for p in Proj}

    def make():
        st = LayerThresholdState(calib, dev)
        st.attach_replan(floor)
        return st

    st, fresh = make(), make()
    st.alpha.mul_(1.7); st.live_dev.mul_(1.7); st.live_host.mul_(0.0)
    for t in (st.gpu_ctr, st.cpu_ctr, st.prom_ctr, st.snap, st.tokens, st.windows_host):
        t.add_(5)
    st.log[:3] = 0.5
    st.prom_units.fill_(3)
    out = st.reset()
    assert out["windows_done"] == 5 and out["tokens"] == 5
    for name, v in vars(fresh).items():
        if isinstance(v, torch.Tensor) and name != "prom_units":
            assert _teq(getattr(st, name).cpu(), v.cpu()), name
    assert bool((st.prom_units == 3).all())             # the re-planner's table: left alone
    if floor:
        assert float(st.live_host.min()) >= floor


# ── runtime / server wiring ────────────────────────────────────────────────
def test_runtime_reset_state_order_and_result():
    from sglang.srt.layers.moe.prism.runtime.context import PrismRuntime

    calls = []
    rec = SimpleNamespace(reset=lambda: calls.append("route"))
    rp = SimpleNamespace(reset=lambda: calls.append("replan") or {"adds": 1}, status=lambda: {"resets": 1})
    ctrl = SimpleNamespace(reset=lambda: calls.append("ctrl") or {"layers": 2})
    rt = SimpleNamespace(_executor=SimpleNamespace(_route_stats=rec), _replan=rp, thr_ctrl=ctrl)
    rt.replan_status = lambda: PrismRuntime.replan_status(rt)
    out = PrismRuntime.reset_state(rt)
    assert calls == ["replan", "route", "ctrl"]
    assert out["replan"] == {"adds": 1} and out["thr_ctrl"] == {"layers": 2} and out["replan_status"] == {"resets": 1}
    # controller alone (re-plan off), no recorder
    rt2 = SimpleNamespace(_executor=SimpleNamespace(_route_stats=None), _replan=None, thr_ctrl=ctrl)
    rt2.replan_status = lambda: PrismRuntime.replan_status(rt2)
    out2 = PrismRuntime.reset_state(rt2)
    assert out2["replan"] is None and out2["replan_status"] is None and "route_stats" not in out2
    with pytest.raises(RuntimeError, match="not built"):
        PrismRuntime.reset_state(SimpleNamespace(_executor=None))


def test_prism_reset_state_without_runtime(monkeypatch):
    from sglang.srt.layers.moe.prism import method

    monkeypatch.setattr(method, "_RUNTIME", None)
    with pytest.raises(RuntimeError, match="not active"):
        method.prism_reset_state()
    monkeypatch.setattr(method, "_RUNTIME", SimpleNamespace(reset_state=lambda: {"ok": 1}))
    monkeypatch.setattr(method, "is_tp_owner", lambda: False)
    assert "skipped" in method.prism_reset_state()
    monkeypatch.setattr(method, "is_tp_owner", lambda: True)
    assert method.prism_reset_state() == {"ok": 1}


def test_scheduler_prism_reset_refuses_when_busy(monkeypatch):
    sched = pytest.importorskip("sglang.srt.managers.scheduler")
    from sglang.srt.layers.moe.prism import method

    called = []
    monkeypatch.setattr(method, "prism_reset_state", lambda: called.append(1) or {"replan": None})
    busy = SimpleNamespace(is_fully_idle=lambda: False, running_batch=SimpleNamespace(reqs=[1]), waiting_queue=[])
    out = sched.Scheduler.prism_reset(busy, sched.PrismResetReqInput())
    assert not out.success and out.busy and "in flight" in out.message and not called
    flushed = []
    idle = SimpleNamespace(is_fully_idle=lambda: True, flush_cache=lambda: flushed.append(1) or True)
    out = sched.Scheduler.prism_reset(idle, sched.PrismResetReqInput())
    assert out.success and out.result == {"replan": None, "cache_flushed": True} and called and flushed
    out = sched.Scheduler.prism_reset(idle, sched.PrismResetReqInput(flush_cache=False))
    assert out.success and "cache_flushed" not in out.result
    monkeypatch.setattr(method, "prism_reset_state", lambda: (_ for _ in ()).throw(RuntimeError("no prism")))
    out = sched.Scheduler.prism_reset(idle, sched.PrismResetReqInput())
    assert not out.success and not out.busy and "no prism" in out.message


def test_reset_endpoint_registered():
    pytest.importorskip("fastapi")
    http = pytest.importorskip("sglang.srt.entrypoints.http_server")
    routes = {getattr(r, "path", None): r for r in http.app.routes}
    assert "/prism/reset" in routes and "POST" in routes["/prism/reset"].methods
    from sglang.srt.managers import tokenizer_control_mixin as tcm

    assert ("prism_reset", tcm.PrismResetReqOutput) in tcm._COMMUNICATOR_SPECS


# ── evidence gate ──────────────────────────────────────────────────────────
def test_min_evidence_counts_prompt(tmp_path):
    rp, _ = _fresh(tmp_path, "a", S(MIN_EVIDENCE_TOKENS=64))
    seq0 = rp._seq
    _route(rp.recorder, 3, pf_tokens=7, seed=1)           # warm-up: 3 decode + 7 prompt tokens
    assert rp.start_job(sync=True) is None and rp.n_deferred == 1 and rp._last_prefill is None
    _route(rp.recorder, 0, pf_tokens=200, seed=2)         # first real request: a 200-token prompt, no decode yet
    job = rp.start_job(sync=True)
    assert job is not None and job.error is None and rp._seq == seq0 + 1
    assert job.tokens == 3                                # decode tokens so far (the warm-up's)
    assert int(rp._last_prefill[0].sum()) == 207 * TOPK   # the warm-up prompt carried into this job
    rp.apply_job(job)
    _route(rp.recorder, 10, pf_tokens=0, seed=3)          # 10 decode tokens, no new prompt
    assert rp.start_job(sync=True) is None


def test_min_evidence_weights_prefill(tmp_path):
    rp, _ = _fresh(tmp_path, "a", S(MIN_EVIDENCE_TOKENS=64, W_PREFILL=0.25))
    _route(rp.recorder, 10, pf_tokens=200, seed=1)        # 10 + 0.25 x 200 = 60 < 64
    assert rp.start_job(sync=True) is None
    _route(rp.recorder, 0, pf_tokens=20, seed=2)          # 10 + 0.25 x 220 = 65
    assert rp.start_job(sync=True) is not None


def test_min_decode_unchanged_blocks_prompt_only(tmp_path):
    rp, _ = _fresh(tmp_path, "a", S(MIN_DECODE_TOKENS=32))
    _route(rp.recorder, 3, pf_tokens=4000, seed=1)        # a long prompt is not decode evidence
    assert rp.start_job(sync=True) is None


def test_evidence_gate_default_off_and_exclusive(tmp_path):
    rp, _ = _fresh(tmp_path, "a")
    assert rp.opts.min_evidence_tokens == 0 and rp.opts.min_decode_tokens == 0
    _route(rp.recorder, 0, pf_tokens=1, seed=1)
    assert rp.start_job(sync=True) is not None
    with pytest.raises(ValueError, match="exclusive"):
        S(MIN_DECODE_TOKENS=8, MIN_EVIDENCE_TOKENS=8)
    assert tr.ReplanOpts.from_env({"SGLANG_PRISM_REPLAN_MIN_EVIDENCE_TOKENS": "128"}).min_evidence_tokens == 128


def test_reset_then_first_request_prompt_starts_job(tmp_path):
    """The benchmark protocol: reset, then one request -- its prompt alone starts a job at prefill end."""
    rp, _ = _fresh(tmp_path, "a", S(MIN_EVIDENCE_TOKENS=64))
    _drive(rp, seed=1)
    rp.reset()
    _route(rp.recorder, 0, pf_tokens=500, seed=2)
    rp.on_prefill_end()
    assert rp._job is not None
    rp._job.done.wait(10)
    assert rp._job.error is None and rp._job.seq == rp._seq_at_load + 1
