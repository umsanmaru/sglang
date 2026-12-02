"""CPU-only contracts for flag-sync: error surfacing (executor check, fatal monitor) and the automatic
coordinator CPU choice. No CUDA, no kt build needed (kt is faked)."""
import ctypes
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from sglang.srt.layers.moe.prism.executor import PrismExecutor


# ── Fix 1: executor check at the first MoE layer of each eager forward ─────

class _Reached(Exception):
    """run_layer got past the flag check into the forward proper."""


@pytest.fixture(autouse=True)
def _no_cuda_capture_query(monkeypatch):
    # the real query needs a CUDA context; these tests run without a GPU
    import torch

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


class FakeCold:
    def __init__(self, error=None):
        self.error, self.checks = error, 0

    def flag_check(self):
        self.checks += 1
        if self.error:
            raise RuntimeError(f"prism flag-sync: the kt coordinator reported an error: {self.error}")


def make_executor(cold, *, flag_sync=True, capture=False, layers=(3, 5, 7)):
    ex = PrismExecutor.__new__(PrismExecutor)
    ex._flag_sync = flag_sync
    ex._cold = cold
    ex._tiers = {l: object() for l in layers}
    ex._force_graph_path = False
    ex._capture_mode_fn = lambda: capture
    ex._plan = SimpleNamespace(dims=SimpleNamespace(intermediate_size=8, hidden_size=8))

    def plan_flow(*a, **k):
        raise _Reached
    ex._plan_flow = plan_flow
    return ex


def run_layer(ex, layer):
    import torch

    x = torch.zeros(4, 8)
    ids = torch.zeros(4, 2, dtype=torch.int64)
    return ex.run_layer(layer, x, ids, torch.ones(4, 2))


def test_coordinator_error_fails_next_prefill():
    cold = FakeCold(error="watchdog: site 3 running > timeout; done written to unblock the GPU")
    ex = make_executor(cold)
    with pytest.raises(RuntimeError, match="flag-sync.*watchdog: site 3"):
        run_layer(ex, 3)
    assert cold.checks == 1


def test_no_error_no_change():
    cold = FakeCold()
    ex = make_executor(cold)
    with pytest.raises(_Reached):
        run_layer(ex, 3)                     # checked, then the forward proceeds
    assert cold.checks == 1
    with pytest.raises(_Reached):
        run_layer(ex, 5)                     # only the first MoE layer checks
    assert cold.checks == 1


def test_no_check_in_graph_path_or_when_off():
    cold = FakeCold(error="boom")
    with pytest.raises(_Reached):
        run_layer(make_executor(cold, capture=True), 3)     # capture / capture warm-up: no host call
    with pytest.raises(_Reached):
        run_layer(make_executor(cold, flag_sync=False), 3)  # flag-sync off: unchanged
    assert cold.checks == 0


def test_cold_backend_flag_check_message():
    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend

    kt = KtColdBackend.__new__(KtColdBackend)
    errs = ["site 2: bad alloc", ""]
    kt.cpuinfer = SimpleNamespace(flag_take_error=lambda: errs.pop(0), flag_stats=lambda: (10, 1, 4))
    with pytest.raises(RuntimeError, match=r"prism flag-sync.*\(1 error\(s\) so far\): site 2: bad alloc"):
        kt.flag_check()
    kt.flag_check()                          # error taken: next check passes
