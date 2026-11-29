"""Routed-expert reads from the HF safetensors checkpoint, in the GPU store orientation.

The turn re-plan (turn_replan.py) reads the blocks it promotes straight from the checkpoint. These helpers
name the checkpoint tensors (DeepSeek-V4 naming) and convert MXFP4 codes / E8M0 scales from the checkpoint
orientation to the store orientation the loader produces (store_formats/loading.py).
"""

from __future__ import annotations

import json
import os

import torch

# checkpoint weight name of each projection: layers.{l}.ffn.experts.{e}.{w}.{weight|scale}
_CKPT_W = {"gate": "w1", "up": "w3", "down": "w2"}


def e8m0_bytes(scales: torch.Tensor) -> torch.Tensor:
    """fp32 powers of two / float8_e8m0fnu / u8 -> E8M0 exponent bytes (same as the loader)."""
    if scales.dtype == torch.uint8:
        return scales
    if scales.dtype == getattr(torch, "float8_e8m0fnu", None):
        return scales.view(torch.uint8)
    bits = scales.float().contiguous().view(torch.int32)
    if torch.any(bits & 0x807FFFFF):
        raise ValueError("mxfp4 scales are not powers of two")
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def expert_rows(w: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One projection of one expert, checkpoint orientation (codes [N, K/2], scales [N, K/32])
    -> store orientation (codes [K/2, N], scales [K/32, N]) with the identity row index. This is
    exactly what the loader's gather produces for a full-K band (store_formats/loading.py)."""
    return (w.view(torch.uint8).t().contiguous(), e8m0_bytes(s).t().contiguous())


class CheckpointReader:
    """Weight map and routed-expert tensor naming of an HF safetensors checkpoint (DeepSeek-V4 naming);
    `_get` reads one tensor."""

    def __init__(self, ckpt_dir: str, name_fmt: str = "layers.{l}.ffn.experts.{e}.{w}.{kind}"):
        self.dir = ckpt_dir
        self.name_fmt = name_fmt
        with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._files: dict = {}

    def _get(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        fn = self.weight_map[name]
        h = self._files.get(fn)
        if h is None:
            h = safe_open(os.path.join(self.dir, fn), "pt")
            self._files[fn] = h
        return h.get_tensor(name)
