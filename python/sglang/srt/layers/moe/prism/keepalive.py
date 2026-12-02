"""EXPERIMENT, superseded by flag-sync (SGLANG_PRISM_FLAG_SYNC, runtime/flag_sync_setup.py): off by default;
kept only to reproduce the earlier measurement. Flag-sync removes the host-node callbacks this works around.

Keep-alive spinners against deep C-state wake latency of the CUDA host-node callback thread.

Measured (fixed-cost decode microbenchmark, Xeon 6741P, governor powersave, C6 170 us / C6P 210 us): when no routed
expert of a layer has kt work, the decode graph's kt submit/sync host nodes start ~195 us after the
preceding GPU op instead of ~60 us -- the callback thread's core has dropped into C6 between nodes.
A busy process on the hyperthread sibling of each core the server is pinned to keeps those physical
cores out of C6 (core C-states need both siblings idle) without touching system-wide settings.

SGLANG_PRISM_KEEPALIVE_CPUS="94,95" (default off): one spinner process per listed CPU, killed with the
server (PR_SET_PDEATHSIG).  The spinners run under SCHED_IDLE: they only get a CPU nobody else wants, so
they keep the core in C0 without taking time from the server threads that share those CPUs (a normal-
priority spinner slowed a multi-turn replay: the scheduler/tokenizer processes share the 4 pinned CPUs)."""
from __future__ import annotations

import ctypes
import logging
import os
import signal
import subprocess
import sys

logger = logging.getLogger(__name__)
_PROCS: list = []


def _die_with_parent():
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)      # PR_SET_PDEATHSIG
    except Exception:
        pass


def start_keepalive(cpus: str | None) -> list:
    if not cpus or _PROCS:
        return _PROCS
    for c in [x.strip() for x in cpus.split(",") if x.strip()]:
        p = subprocess.Popen([sys.executable, "-S", "-c",
                              f"import os; os.sched_setaffinity(0, {{{int(c)}}}); "
                              f"os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))\nwhile True: pass"],
                             preexec_fn=_die_with_parent, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _PROCS.append(p)
    logger.info("[prism] keep-alive spinners on CPUs %s (pids %s)", cpus, [p.pid for p in _PROCS])
    return _PROCS
