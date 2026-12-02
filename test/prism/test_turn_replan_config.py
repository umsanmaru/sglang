"""turn_replan configuration -- CPU unit tests (no kernels).

* Configuration in one place: every SGLANG_PRISM_REPLAN_* knob is defined (and commented) in
  runtime/config.py and passed in as ReplanSettings; turn_replan.py reads no environment.
* KT_SKIP defaults off, and no kt skip count is reported then.
* IncSolver.set_base is idempotent.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

import test_turn_replan as base
from sglang.srt.layers.moe.prism import turn_replan as tr
from sglang.srt.layers.moe.prism.runtime import config as cfgmod

S = base.settings


# ── configuration ──────────────────────────────────────────────────────────
def test_turn_replan_reads_no_environment():
    src = Path(tr.__file__).read_text()
    for bad in (r"\benviron\b", r"\bgetenv\b", r"__import__"):
        assert not re.search(bad, src), f"turn_replan.py still uses {bad}"


def test_every_replan_knob_is_in_config():
    """Every SGLANG_PRISM_REPLAN_* name the re-plan code mentions has a commented _ENV_ entry in config.py."""
    used = set(re.findall(r"SGLANG_PRISM_REPLAN_[A-Z_]+[A-Z]", Path(tr.__file__).read_text()))
    cfg_src = Path(cfgmod.__file__).read_text()
    defined = dict(re.findall(r'^(_ENV_REPLAN_[A-Z_]+) = "(SGLANG_PRISM_REPLAN_[A-Z_]+)"', cfg_src, re.M))
    names = set(defined.values())
    missing = {u for u in used if u not in names and not any(n.startswith(u) for n in names)}
    assert not missing, missing
    lines = cfg_src.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("_ENV_REPLAN_"):
            j = i - 1
            while j >= 0 and lines[j].startswith("_ENV_REPLAN_"):
                j -= 1                     # a group of names may share one comment
            assert lines[j].startswith("#"), f"no comment for {line}"
    for knob in ("MAX_JOB_MB", "LAYERS_PER_STEP", "W_PREFILL", "KT_SKIP", "WARM_SKIP", "SCAN_NS_PER_KB",
                 "DEBUG_NOPOISON", "STRICT", "ASYNC_APPLY", "STAGE_LIGHT", "GATE", "PREFILL_VRAM"):
        assert f"SGLANG_PRISM_REPLAN_{knob}" in names


def test_settings_defaults_and_parse():
    d = cfgmod.ReplanSettings.from_env({})
    assert d == cfgmod.ReplanSettings()
    assert (d.strict, d.max_job_mb, d.layers_per_step, d.w_prefill, d.kt_skip, d.warm_skip, d.scan_ns_per_kb,
            d.debug_nopoison) == (False, 1024.0, 6, 1.0, False, True, 2.0, False)
    s = S(STRICT=1, MAX_JOB_MB=64, LAYERS_PER_STEP=2, W_PREFILL=0.5, KT_SKIP=1, WARM_SKIP=0, SCAN_NS_PER_KB=0,
          DEBUG_NOPOISON=1, ASYNC_APPLY=1)
    assert (s.strict, s.max_job_mb, s.layers_per_step, s.w_prefill, s.kt_skip, s.warm_skip, s.scan_ns_per_kb,
            s.debug_nopoison, s.opts.async_apply) == (True, 64.0, 2, 0.5, True, False, 0.0, True, True)


def test_replanner_uses_settings_not_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_MIN_DECODE_TOKENS", "32")
    monkeypatch.setenv("SGLANG_PRISM_REPLAN_MAX_JOB_MB", "1")
    rp, _, _ = base._replanner(tmp_path)
    assert rp.opts.min_decode_tokens == 0 and rp.max_job_bytes == 1024 * 2 ** 20
    rp2, _, _ = base._replanner(tmp_path, settings=S(MAX_JOB_MB=8, LAYERS_PER_STEP=3, W_PREFILL=0.25,
                                                    SCAN_NS_PER_KB=5))
    assert rp2.max_job_bytes == 8 * 2 ** 20 and rp2.layers_per_step == 3 and rp2.w_prefill == 0.25
    assert rp2.solver.scan_ns_per_kb == 5.0


def test_kt_skip_default_off(tmp_path):
    rp, _, _ = base._replanner(tmp_path)
    assert rp._kt_decode_skip is False
    row = rp.apply_job(rp.start_job(sync=True, prior_only=True))
    assert "kt" not in row["skips"]                       # no kt count when nothing can be skipped there
    rp1, _, _ = base._replanner(tmp_path, settings=S(KT_SKIP=1))
    assert rp1._kt_decode_skip is True
    assert "kt" in rp1.apply_job(rp1.start_job(sync=True, prior_only=True))["skips"]


def test_set_base_idempotent(tmp_path):
    rp, _, _ = base._replanner(tmp_path)
    s = rp.solver
    lat1, lat0 = s.lat.copy(), s.lat0.copy()
    assert not np.array_equal(lat1, lat0)                 # the fixture has promotable, non-full regions
    kd = np.array([{0: base.H, 1: base.H, 2: base.I}[int(p)] for p in s.rp])
    nc = np.array([{0: base.I, 1: base.I, 2: base.H}[int(p)] for p in s.rp])
    s.region_lat(s.hh_base, s.scale(rp.prior))            # build the cached curves
    s.set_base(s.hh_base, kd, nc)
    assert np.array_equal(s.lat, lat1) and np.array_equal(s.lat0, lat0)
    assert getattr(s, "_curve", None) is None             # curves rebuilt from the new lat
