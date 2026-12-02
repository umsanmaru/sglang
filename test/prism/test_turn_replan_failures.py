"""turn_replan failure handling -- CPU unit tests (no kernels).

* Observable state: status(), load-time fill result, job counters.
* No silent disabling: one WARNING when re-plan turns off; SGLANG_PRISM_REPLAN_STRICT=1 fail-stops instead
  (terminate function injected so pytest survives).
* A failure inside an apply is fatal in every mode.
* The decode hook goes through the graph runner's pre-replay callback list; failing to install it raises.
"""
from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_turn_replan as base
from sglang.srt.layers.moe.prism import turn_replan as tr

S = base.settings


class Fatal:
    """Injected fail-stop: records the message instead of killing the process."""

    def __init__(self):
        self.calls = []

    def __call__(self, msg):
        self.calls.append(msg)


def _ready(job):
    job.done.set()
    return job


# ── status / non-strict ────────────────────────────────────────────────────
def test_status_and_load_fill(tmp_path):
    rp, _, _ = base._replanner(tmp_path)
    st = rp.status()
    assert st["enabled"] and st["load_fill"] == "pending" and st["jobs_applied"] == 0 and not st["strict"]
    assert st["disabled_reason"] is None and st["last_error"] is None and not st["hook_installed"]
    assert st["kt_skip"] is False
    rp._initial_fill()
    st = rp.status()
    assert st["load_fill"] == "ok" and st["jobs_applied"] == 1 and st["jobs_failed"] == 0


def test_load_fill_failure_is_reported(tmp_path, monkeypatch, caplog):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, on_fatal=fatal)
    monkeypatch.setattr(rp, "plan_target", lambda f: (_ for _ in ()).throw(ValueError("bad asset")))
    with caplog.at_level(logging.WARNING, logger=tr.logger.name):
        rp._initial_fill()
    st = rp.status()
    assert st["load_fill"] == "failed" and st["jobs_failed"] == 1 and "bad asset" in st["last_error"]
    assert st["enabled"] and not fatal.calls                 # non-strict: the delta tier stays empty, re-plan on
    assert any("load-time fill failed" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_failed_job_counted_not_silent(tmp_path, caplog):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, on_fatal=fatal)
    rp._initialized = True
    job = tr.Job(seq=7, t_start=0.0); job.error = "OSError('short read')"
    rp._job = _ready(job)
    with caplog.at_level(logging.WARNING, logger=tr.logger.name):
        rp.on_decode_step()
    st = rp.status()
    assert rp._job is None and st["enabled"] and st["jobs_failed"] == 1 and "short read" in st["last_error"]
    assert not fatal.calls
    assert sum(r.levelno == logging.WARNING for r in caplog.records) == 1


def test_hook_exception_disables_with_one_warning(tmp_path, caplog):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, on_fatal=fatal)
    rp._initialized = True
    rp._job = "not a job"                                   # AttributeError inside the hook
    with caplog.at_level(logging.WARNING, logger=tr.logger.name):
        rp.on_decode_step()
        rp.on_decode_step()                                 # disabled: no second line
    st = rp.status()
    assert not st["enabled"] and "decode step hook" in st["disabled_reason"] and not fatal.calls
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1 and "disabled" in warns[0].getMessage()


# ── strict mode ────────────────────────────────────────────────────────────
def test_strict_failed_job_stops(tmp_path):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, settings=S(STRICT=1), on_fatal=fatal)
    assert rp.status()["strict"]
    rp._initialized = True
    job = tr.Job(seq=3, t_start=0.0); job.error = "boom"
    rp._job = _ready(job)
    rp.on_decode_step()
    assert len(fatal.calls) == 1 and "strict" in fatal.calls[0] and not rp.enabled


def test_strict_hook_exception_stops(tmp_path):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, settings=S(STRICT=1), on_fatal=fatal)
    rp._initialized = True
    rp._job = "not a job"
    rp.on_decode_step()
    assert len(fatal.calls) == 1 and "decode step hook" in fatal.calls[0]


def test_strict_async_fallback_stops(tmp_path):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, settings=S(STRICT=1, ASYNC_APPLY=1), on_fatal=fatal)  # CPU: no CUDA
    assert len(fatal.calls) == 1 and "no CUDA device" in fatal.calls[0]
    fatal2 = Fatal()
    rp2, _, _ = base._replanner(tmp_path, settings=S(ASYNC_APPLY=1), on_fatal=fatal2)        # non-strict: logged
    assert not fatal2.calls and "no CUDA device" in rp2.status()["async_fallback"]


def test_default_terminate_is_flag_monitor_helper(tmp_path):
    from sglang.srt.layers.moe.prism.runtime.flag_monitor import terminate_server

    rp, _, _ = base._replanner(tmp_path)
    assert rp.on_fatal is terminate_server


# ── apply failures are fatal in every mode ─────────────────────────────────
@pytest.mark.parametrize("where", ["_restore_batch", "_poison_batch", "_update_skips", "_update_prefill_set"])
def test_apply_failure_midway_is_fatal(tmp_path, monkeypatch, where):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, on_fatal=fatal)      # non-strict
    rp._initial_fill()
    rp.recorder = SimpleNamespace(route=base.torch.zeros(base.L, base.E, dtype=base.torch.int64),
                                  route_prefill=base.torch.zeros(base.L, base.E, dtype=base.torch.int64))
    rp.recorder.route[:, 5] = 4000
    job = rp.start_job(sync=True)
    assert job.error is None
    orig, n = getattr(rp, where), [0]

    def flaky(*a, **kw):
        n[0] += 1
        if n[0] >= 2:
            raise RuntimeError("simulated failure")
        return orig(*a, **kw)
    monkeypatch.setattr(rp, where, flaky)
    rp._job = job
    rp.on_decode_step()
    assert len(fatal.calls) == 1 and "FATAL" in fatal.calls[0] and "simulated failure" in fatal.calls[0]
    st = rp.status()
    assert not st["enabled"] and st["disabled_reason"].startswith("fatal")
    with pytest.raises(tr.ReplanFatal):                       # direct callers unwind too
        rp.apply_job(rp.start_job(sync=True, prior_only=True))


def test_load_fill_apply_failure_is_fatal(tmp_path, monkeypatch):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, on_fatal=fatal)
    monkeypatch.setattr(rp, "_apply_key", lambda *a: (_ for _ in ()).throw(RuntimeError("copy failed")))
    rp._initial_fill()
    assert len(fatal.calls) == 1 and rp.status()["load_fill"] == "failed" and not rp.enabled


def test_async_switch_failure_is_fatal(tmp_path, monkeypatch):
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, on_fatal=fatal)
    monkeypatch.setattr(rp, "_flip_layer_inner", lambda *a: (_ for _ in ()).throw(RuntimeError("index_copy_")))
    with pytest.raises(tr.ReplanFatal):
        rp._flip_layer(None, 0, {}, None)
    assert len(fatal.calls) == 1 and "switch" in fatal.calls[0]


def test_async_build_other_error_not_fatal(tmp_path, monkeypatch):
    """A build only writes scratch / landing buffers: a non-OOM build error turns re-plan off (non-strict)."""
    fatal = Fatal()
    rp, _, _ = base._replanner(tmp_path, on_fatal=fatal)
    rp._initial_fill()
    rp.recorder = SimpleNamespace(route=base.torch.zeros(base.L, base.E, dtype=base.torch.int64),
                                  route_prefill=base.torch.zeros(base.L, base.E, dtype=base.torch.int64))
    rp.recorder.route[:, 6] = 4000
    job = rp.start_job(sync=True)
    rp.opts.async_apply = True
    monkeypatch.setattr(rp, "_build_layer", lambda j, l: (_ for _ in ()).throw(AssertionError("not contiguous")))
    rp._job = job
    rp.on_decode_step()
    assert not fatal.calls and not rp.enabled and "not contiguous" in rp.status()["disabled_reason"]


# ── decode hook ────────────────────────────────────────────────────────────
def test_hook_registers_through_callback(tmp_path):
    rp, _, _ = base._replanner(tmp_path)
    got = []
    tr.install_decode_hook(rp, register=got.append)
    assert got == [rp.on_decode_step] and rp.status()["hook_installed"]


def test_hook_registration_failure_raises(tmp_path, monkeypatch):
    rp, _, _ = base._replanner(tmp_path)

    def broken(fn):
        raise AttributeError("no callback list")
    with pytest.raises(RuntimeError, match="pre-replay hook could not be installed"):
        tr.install_decode_hook(rp, register=broken)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.runner.decode_cuda_graph_runner", None)
    with pytest.raises(RuntimeError, match="refusing to start"):
        tr.install_decode_hook(rp)
    assert not rp.hook_installed


def test_graph_runner_pre_replay_callbacks():
    try:
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as m
    except Exception as err:                    # heavy imports; the source check still runs
        src = (Path(tr.__file__).parents[3] / "model_executor/runner/decode_cuda_graph_runner.py").read_text()
        assert "def register_pre_replay_callback" in src and "for fn in _PRE_REPLAY_CALLBACKS:" in src
        pytest.skip(f"decode_cuda_graph_runner not importable on this host: {err!r}")
    ex = inspect.getsource(m.DecodeCudaGraphRunner.execute)
    assert ex.index("_PRE_REPLAY_CALLBACKS") < ex.index("load_batch")
    calls = []
    fn = lambda: calls.append(1)            # noqa: E731
    try:
        m.register_pre_replay_callback(fn)
        m.register_pre_replay_callback(fn)  # idempotent
        assert m._PRE_REPLAY_CALLBACKS.count(fn) == 1
    finally:
        m._PRE_REPLAY_CALLBACKS[:] = [f for f in m._PRE_REPLAY_CALLBACKS if f is not fn]


def test_runtime_replan_status():
    from sglang.srt.layers.moe.prism.runtime.context import PrismRuntime

    assert PrismRuntime.replan_status(SimpleNamespace(_replan=None)) is None
    fake = SimpleNamespace(status=lambda: {"enabled": True})
    assert PrismRuntime.replan_status(SimpleNamespace(_replan=fake)) == {"enabled": True}
