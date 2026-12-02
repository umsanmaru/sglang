"""Fail-stop for kt flag-sync coordinator errors (kt cpu_backend/flag_sync.h).

Any error the coordinator reports means the CPU expert partial of a graph decode step was wrong:

  watchdog release   a site ran, or a doorbell stayed unanswered, longer than KT_FLAG_TIMEOUT_MS, and the
                     kt watchdog wrote `done` itself so the GPU stream would not hang. The step consumed
                     an undefined partial, and the stuck kt task is not cancelled: it may still write into
                     the staging buffers later. Nothing about the server's state can be trusted.
  task error         a kt task threw (or the doorbell named an unknown site). The partial is undefined
                     too, so this is treated the same way.

Graph replay runs no Python, so an exception raised in the forward cannot catch these during decode. A
daemon thread polls kt's error counter (`flag_stats()[1]`, not consuming) a few times per second; on an
increase it takes the message (`flag_take_error()`), logs one CRITICAL line, flushes the log handlers and
terminates the server the way SGLang does for a failed scheduler: SIGQUIT to the parent (the engine,
whose handler kills the process tree) when this process is a multiprocessing child, then SIGKILL to this
process and its children. The executor's check at the first MoE layer of each eager forward
(PrismExecutor._flag_check) stays as a second line of defence.
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

#: poll period of the monitor thread
POLL_S = 0.2


def classify(msg: str) -> str:
    return "watchdog release" if msg.startswith("watchdog:") else "kt task error"


def terminate_server(message: str) -> None:
    """Default fatal action: stop this server process tree (SGLang's scheduler-failure path)."""
    for h in list(logging.getLogger().handlers) + list(logger.handlers):
        try:
            h.flush()
        except Exception:
            pass
    try:
        sys.stderr.flush()
    except Exception:
        pass
    try:
        import multiprocessing

        if multiprocessing.parent_process() is not None:
            # same as run_scheduler_process on an exception: the engine's SIGQUIT handler kills the tree
            os.kill(os.getppid(), signal.SIGQUIT)
    except Exception:
        pass
    try:
        from sglang.srt.utils import kill_process_tree

        kill_process_tree(os.getpid(), include_parent=False, wait_timeout=None)
    except Exception:
        pass
    os.kill(os.getpid(), signal.SIGKILL)


class FlagSyncMonitor:
    """Polls a kt CPUInfer (flag-sync build) for coordinator errors; calls `on_fatal(message)` on one."""

    def __init__(self, cpuinfer, *, poll_s: float = POLL_S,
                 on_fatal: Optional[Callable[[str], None]] = None, log: logging.Logger = logger):
        self._ci = cpuinfer
        self._poll_s = poll_s
        self._on_fatal = on_fatal or terminate_server
        self._log = log
        self._stop = threading.Event()
        self._base = self._errors()
        self.fired: Optional[str] = None
        self._thread = threading.Thread(target=self._run, name="prism_flag_mon", daemon=True)

    def _errors(self) -> int:
        return int(self._ci.flag_stats()[1])

    def start(self) -> "FlagSyncMonitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def poll_once(self) -> bool:
        """One check; True if it fired."""
        n = self._errors()
        if n <= self._base:
            return False
        err = self._ci.flag_take_error() or "(message already taken)"
        msg = (f"prism flag-sync FATAL ({classify(err)}, {n - self._base} new coordinator error(s)): {err}. "
               f"The CPU expert partial of a graph decode step was undefined and server state can no longer "
               f"be trusted; shutting the server down. Restart it; SGLANG_PRISM_FLAG_SYNC=0 uses the "
               f"host-node path, KT_FLAG_TIMEOUT_MS sets the watchdog timeout.")
        self.fired = msg
        self._log.critical("[prism] %s", msg)
        self._on_fatal(msg)
        return True

    def _run(self) -> None:
        while not self._stop.wait(self._poll_s):
            try:
                if self.poll_once():
                    return
            except Exception as e:      # the monitor must never take the server down by itself
                self._log.warning("[prism] flag-sync monitor poll failed: %r", e)
