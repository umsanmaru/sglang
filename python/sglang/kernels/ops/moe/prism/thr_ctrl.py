"""Launcher for the online threshold controller step (`csrc/moe/prism_thr_ctrl.cuh`).

The driver and the buffer contract live in `srt/layers/moe/prism/thr_ctrl.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_prism_thr_ctrl_module() -> Module:
    return load_jit(
        "prism_thr_ctrl",
        cuda_files=["moe/prism/prism_thr_ctrl.cuh"],
        cuda_wrappers=[("thr_ctrl_step", "thr_ctrl_step")],
    )


def warmup_jit() -> None:
    _jit_prism_thr_ctrl_module()


def thr_ctrl_step(
    *,
    live_dev: torch.Tensor,
    calib_dev: torch.Tensor,
    live_host: torch.Tensor,
    gpu_ctr: torch.Tensor,
    cpu_ctr: torch.Tensor,
    delta_ctr: torch.Tensor,
    skip_ctr: torch.Tensor,
    skip_units: torch.Tensor,
    ids: torch.Tensor,
    snap: torch.Tensor,
    tokens: torch.Tensor,
    alpha: torch.Tensor,
    log: torch.Tensor,
    windows_host: torch.Tensor,
    window: int,
    mu: float,
    alpha_min: float,
    alpha_max: float,
    targets: Sequence[float],
    units_per_token: Sequence[float],
    host_floor: float = 0.0,
) -> None:
    """Launches one controller step for one layer on the current stream (no host sync).

    skip_units [3, E] int64 and ids (this step's routed expert ids, 1-D int32/int64) are optional
    (empty tensors = off); host_floor > 0 makes the host table max(calib * alpha, host_floor)."""
    _jit_prism_thr_ctrl_module().thr_ctrl_step(
        live_dev, calib_dev, live_host, gpu_ctr, cpu_ctr, delta_ctr, skip_ctr, skip_units, ids,
        snap, tokens, alpha, log, windows_host,
        int(window), float(mu), float(alpha_min), float(alpha_max),
        *(float(t) for t in targets), *(float(u) for u in units_per_token), float(host_floor),
    )
