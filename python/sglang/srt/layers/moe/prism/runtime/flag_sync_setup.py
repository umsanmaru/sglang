"""Start-up of flag-sync (SGLANG_PRISM_FLAG_SYNC=1): probe, then coordinator CPU, coordinator, monitor.

Stream memops are not usable on every GPU / driver model (some vGPU set-ups, old drivers), and a symbol
check proves nothing. So before any graph is captured the coordinator is started unpinned and kt runs one
real GPU round trip on a private stream (KtColdBackend.flag_sync_probe -> kt FlagSync::probe_device:
device attribute check, write/wait memops, coordinator answer, bounded by PROBE_TIMEOUT_MS). Then the
coordinator is stopped again, and:

  probe passed   pick the coordinator CPU (coord_cpu.py), restart the coordinator pinned there, verify the
                 pinning, start the fatal-error monitor (flag_monitor.py); decode uses flag-sync.
  probe failed   (kt build without flag-sync, missing driver entry points, capability absent, enqueue
                 error, timeout) no exception: one WARNING says why, the coordinator stays stopped (no
                 spinning thread is left), and the whole process uses the host-node path.

The chosen path is logged once at INFO ("prism cold dispatch: flag_sync | host_nodes") and kept on the
runtime (PrismRuntime.cold_dispatch) so a benchmark can record which path it measured.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_MS = 3000
FLAG_SYNC = "flag_sync"
HOST_NODES = "host_nodes"

_warned = False


@dataclass
class FlagSyncSetup:
    dispatch: str                     # FLAG_SYNC | HOST_NODES
    reason: str = ""                  # why flag-sync is not used ("" when it is)
    coord_cpu: int = -1
    monitor: Optional[object] = None


def fallback_warning(reason: str) -> str:
    return ("SGLANG_PRISM_FLAG_SYNC=1 was requested, but flag-sync is NOT usable on this GPU/driver: "
            f"{reason}. Decode uses the host-node (cudaLaunchHostFunc) path instead and will be slower. "
            "Unset SGLANG_PRISM_FLAG_SYNC (or set it to 0) to silence this warning.")


def _stop(cold, log) -> None:
    try:
        cold.flag_sync_stop()
    except Exception as e:
        log.warning("[prism] flag-sync coordinator stop failed: %r", e)


def setup_flag_sync(cold, cfg, device=None, log: logging.Logger = logger, *,
                    probe_timeout_ms: int = PROBE_TIMEOUT_MS,
                    resolve: Optional[Callable] = None, verify: Optional[Callable] = None,
                    monitor_factory: Optional[Callable] = None) -> FlagSyncSetup:
    """Never raises for an unusable flag-sync; returns the dispatch to use."""
    global _warned
    reason = ""
    try:
        cold.flag_sync_start(-1, cfg.flag_sync_spin_us, cfg.flag_sync_sleep_us)   # unpinned, probe only
    except Exception as e:
        reason = f"the kt coordinator could not start ({e})"
    else:
        try:
            reason = cold.flag_sync_probe(probe_timeout_ms) or ""
        except Exception as e:
            reason = f"the start-up probe failed ({e})"
        _stop(cold, log)
    if not reason:
        if resolve is None or verify is None:
            from sglang.srt.layers.moe.prism.runtime.coord_cpu import resolve_coord_cpu, verify_coord_pinned

            resolve = resolve or resolve_coord_cpu
            verify = verify or verify_coord_pinned
        coord = resolve(cfg.flag_sync_cpu, cpuinfer_threads=cfg.cpuinfer_threads, device=device, log=log)
        try:
            cold.flag_sync_start(coord, cfg.flag_sync_spin_us, cfg.flag_sync_sleep_us)
        except Exception as e:
            reason = f"the kt coordinator could not restart after a passing probe ({e})"
        else:
            verify(coord, log=log)
            if monitor_factory is None:
                from sglang.srt.layers.moe.prism.runtime.flag_monitor import FlagSyncMonitor

                def monitor_factory(ci):
                    return FlagSyncMonitor(ci, log=log).start()
            # any coordinator error (watchdog release or kt task error) is fatal: flag_monitor.py
            mon = monitor_factory(cold.cpuinfer)
            log.info("[prism] flag-sync on: probe passed, coordinator cpu=%d spin=%dus sleep=%dus",
                     coord, cfg.flag_sync_spin_us, cfg.flag_sync_sleep_us)
            return FlagSyncSetup(FLAG_SYNC, "", coord, mon)
    if getattr(cold, "flag_sync_on", False):
        _stop(cold, log)                    # leave no spinning coordinator behind
    if not _warned:
        _warned = True
        log.warning("[prism] %s", fallback_warning(reason))
    return FlagSyncSetup(HOST_NODES, reason)
