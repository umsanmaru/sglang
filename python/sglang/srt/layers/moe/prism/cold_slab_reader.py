"""Turn re-plan cold source: delta-tier blocks read from kt's in-memory cold slab instead of the checkpoint.

The re-plan (turn_replan.py) promotes 32-row blocks of warm / cold rows into its GPU delta tier.  A promoted
cold block used to be re-read from the safetensors checkpoint (turn_replan.BlockReader), which reads the
whole ``[N, K/2]`` expert tensor to get a few K slices.  kt already holds exactly those bytes in memory: its
packed cold weights.  This module extracts them, byte for byte, in the delta tier's format (the arrays of
``BlockReader.blocks_np``: codes ``[nb, 16, N]`` u8, scales ``[nb, 1, N]`` E8M0 u8).  Pure numpy, read-only.

Layout read here (slab layout tag ``kt_tile4``: cpu_cold ``kt_tile_k2_mxfp4``, kt ``TILE_MXFP4_MOE_TP``)
---------------------------------------------------------------------------------------------------
* One page-aligned slab per (NUMA node, proj); expert blocks at 64-byte-aligned byte offsets
  ``expert_off[E+1]`` (kt ``AMX_MOE_BASE::alloc_cold_slabs``).  kt node i holds the N rows
  ``[n_start, n_start + n)`` of the projection (its N shard), and of every expert only its cold rows, in
  the order of the padded cold store (row_off / k_index; ``k_e`` = row_off[e+1] - row_off[e], a multiple
  of 32).
* Expert block (``GemmKernelTileK2MXFP4::BufferB``): codes, ``n * k_e / 2`` bytes, padded to 64; then the
  E8M0 scales transposed, ``[k_e / 32][n]``.
* Codes are a byte permutation of the checkpoint's nibble bytes (``ktm4_off``): byte ``(n, p)`` of the
  ``[n, k_e/2]`` source sits at ``(n & 63) + (p & 15) * 64 + ((n >> 6) & 3) * 1024 + (p >> 4) * 4096 +
  (n >> 8) * 4096 * (k_e / 32)``.  So local tile column c (32 k = one checkpoint scale group) is, per 256-n
  super s, one 4 KiB chunk at ``s * 4096 * (k_e/32) + c * 4096`` laid ``[g 4][j 16][t 64]`` (n = 256 s +
  64 g + t, pair j); transposed to ``[j][256 s + 64 g + t]`` it is the delta block's ``[16, n]`` codes.
* Scales: the loader hands kt bf16 ``e << 7`` (exact) and kt stores ``(b >> 7) & 0xFF`` = e.
* A checkpoint block b of expert e sits at local column c when its 32 cold-store rows ``row_off[e] + 32 c
  ... + 31`` hold k = 32 b ... 32 b + 31 (the loader gathers whole 32-row blocks); ``cols()`` is that map.

Anything else (other layouts, geometry that does not add up) is refused at registration with
``SlabUnavailable`` and the re-plan keeps reading the checkpoint.  The re-planner also compares a few
extracted blocks with the checkpoint at start-up (turn_replan.TurnReplanner._select_cold_source), which
guards against a kt layout change this module does not know about.

Lifetime and concurrency: the slabs belong to kt for the life of the process (kt never frees or rewrites
them after load_weights; the re-plan writes score tables, never weights).  The numpy views here are
read-only and keep a reference to the kt wrapper.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import as_strided

BLK = 32                # delta-tier block: 32 K rows = one E8M0 scale group
CODE_ROWS = BLK // 2     # code bytes per block per column
SUPER = 256              # kt tile super (n)
COL_BYTES = 4096         # one tile column (32 k x 256 n nibbles)
LAYOUTS = ("kt_tile4",)  # slab layout tags this module can read (kernels.cold_slab_layout)


class SlabUnavailable(RuntimeError):
    """kt's slab cannot serve the delta tier (layout unknown, geometry inconsistent)."""


def _align64(x: int) -> int:
    return (x + 63) // 64 * 64


def _host_view(ptr: int, nbytes: int) -> np.ndarray:
    """Read-only uint8 view of host memory owned by kt (no copy)."""
    a = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(ptr))
    a.flags.writeable = False
    return a


@dataclass
class _NodeSlab:
    node: int
    n_start: int
    n: int
    buf: np.ndarray            # u8 [bytes], read-only view of the slab
    expert_off: np.ndarray     # int64 [E+1] byte offsets
    k: np.ndarray              # int64 [E] padded cold k per expert


@dataclass
class _KeySlabs:
    nodes: list                # _NodeSlab, sorted by n_start (they tile [0, N))
    cols: np.ndarray           # int64 [E, nb]: local tile column of block b of expert e, -1 = not a cold block
    owner: object = None       # keeps the kt wrapper alive
    blocks: int = field(default=0)


def block_columns(row_off, k_index, real_rows, num_experts: int, nb: int) -> np.ndarray:
    """[E, nb] local tile column of each checkpoint block in the padded cold store, -1 where the block's
    32 rows are not one aligned, ascending, real 32-row run of that expert."""
    ro = np.asarray(row_off, np.int64)
    ki = np.asarray(k_index, np.int64)
    real = np.asarray(real_rows, np.int64)
    cols = np.full((num_experts, nb), -1, np.int64)
    n = ki.size
    if n == 0:
        return cols
    owner = np.repeat(np.arange(num_experts), np.diff(ro))
    pos = np.arange(n)
    local = pos - ro[owner]
    real_end = ro[:-1] + real
    st = np.nonzero((local % BLK == 0) & (ki % BLK == 0) & (local + BLK <= real[owner]))[0]
    if st.size:
        endp = st + BLK - 1
        ok = (endp < n)
        st, endp = st[ok], endp[ok]
        ok = (owner[endp] == owner[st]) & (endp < real_end[owner[st]]) & (ki[endp] == ki[st] + BLK - 1)
        good = np.concatenate([[0], np.cumsum(np.diff(ki) == 1)])
        ok &= (good[endp] - good[st]) == BLK - 1     # every step inside the block is +1
        st = st[ok]
        cols[owner[st], ki[st] // BLK] = local[st] // BLK
    return cols


class ColdSlabReader:
    """Delta-tier blocks of (layer, proj) from kt's cold slabs.  N / K: {proj: columns / K of the projection}."""

    def __init__(self, N: dict, K: dict, num_experts: int):
        self.N, self.K, self.E = dict(N), dict(K), int(num_experts)
        self._keys: dict = {}

    # ── registration ──────────────────────────────────────────────────────────
    def add(self, layer: int, p: str, desc: dict) -> None:
        """desc: KtColdBackend.replan_cold_slabs(layer, proj).  Raises SlabUnavailable (nothing registered)."""
        where = f"L{layer} {p}"
        if desc is None:
            raise SlabUnavailable(f"{where}: kt exposes no cold slab / re-plan index for this layer")
        if desc.get("layout") not in LAYOUTS:
            raise SlabUnavailable(f"{where}: slab layout {desc.get('layout')!r} has no block reader "
                                  f"(readable: {list(LAYOUTS)})")
        ro, ki, real = (np.asarray(a, np.int64) for a in desc["index"][:3])
        E, N, nb = self.E, self.N[p], self.K[p] // BLK
        if ro.size != E + 1 or ki.size != int(ro[-1]) or real.size != E:
            raise SlabUnavailable(f"{where}: cold index shape (row_off {ro.size}, k_index {ki.size}) != E {E}")
        k_pad = np.diff(ro)
        if (k_pad % BLK).any():
            raise SlabUnavailable(f"{where}: padded cold k not a multiple of {BLK}")
        nodes = []
        for s in desc["slabs"]:
            n, k = int(s["n"]), np.asarray(s["k"], np.int64)
            eo = np.asarray(s["expert_off"], np.int64)
            w = f"{where} node {s['node']}"
            if n <= 0 or n % SUPER or ("shard_rows" in s and int(s["shard_rows"]) != n):
                raise SlabUnavailable(f"{w}: node rows {n} (shard {s.get('shard_rows')}) not a positive multiple "
                                      f"of {SUPER}")
            if k.size != E or not np.array_equal(k, k_pad):
                raise SlabUnavailable(f"{w}: kt packed k != the re-plan's padded cold index")
            if eo.size != E + 1 or (eo % 64).any() or (np.diff(eo) < 0).any():
                raise SlabUnavailable(f"{w}: bad expert_off table")
            need = np.array([_align64(n * int(ke) // 2) + n * int(ke) // BLK for ke in k], np.int64)
            if (np.diff(eo) < need).any() or int(eo[-1]) > int(s["bytes"]) or not int(s["ptr"]):
                raise SlabUnavailable(f"{w}: expert blocks do not fit the slab (layout changed?)")
            nodes.append(_NodeSlab(node=int(s["node"]), n_start=int(s["n_start"]), n=n,
                                   buf=_host_view(int(s["ptr"]), int(s["bytes"])), expert_off=eo, k=k))
        if not nodes:
            raise SlabUnavailable(f"{where}: no node slabs")
        nodes.sort(key=lambda x: x.n_start)
        at = 0
        for x in nodes:
            if x.n_start != at:
                raise SlabUnavailable(f"{where}: node N shards do not tile [0, {N}) "
                                      f"({[(y.node, y.n_start, y.n) for y in nodes]})")
            at += x.n
        if at != N:
            raise SlabUnavailable(f"{where}: node N shards cover {at} of {N} columns")
        cols = block_columns(ro, ki, real, E, nb)
        self._keys[(layer, p)] = _KeySlabs(nodes=nodes, cols=cols, owner=desc.get("owner"),
                                           blocks=int((cols >= 0).sum()))

    def covers(self, layer: int, p: str) -> bool:
        return (layer, p) in self._keys

    def cols(self, layer: int, p: str) -> np.ndarray:
        """[E, nb] local tile column per checkpoint block (-1 = not served from the slab)."""
        return self._keys[(layer, p)].cols

    def node_layout(self, layer: int, p: str) -> list:
        """[(node, n_start, n)] in N order (diagnostics / logs)."""
        return [(x.node, x.n_start, x.n) for x in self._keys[(layer, p)].nodes]

    # ── reads ─────────────────────────────────────────────────────────────────
    def block_bytes(self, p: str) -> int:
        return CODE_ROWS * self.N[p] + self.N[p]

    def gather(self, layer: int, e: int, p: str, blks, dst_c: np.ndarray, dst_s: np.ndarray, js) -> int:
        """Blocks `blks` of expert e into dst_c[js] ([*, 16, N] u8) / dst_s[js] ([*, 1, N] u8).  Returns the
        bytes written.  numpy copies only (they release the GIL); KeyError if a block is not in the slab."""
        ks = self._keys[(layer, p)]
        cols = ks.cols[e, np.asarray(blks, np.int64)]
        if cols.size == 0:
            return 0
        if (cols < 0).any():
            raise KeyError(f"L{layer} e{e} {p}: blocks {np.asarray(blks)[cols < 0].tolist()} are not cold "
                           "blocks of the slab")
        js = np.asarray(js, np.int64)
        nb = cols.size
        run = bool(js[-1] - js[0] == nb - 1 and (nb == 1 or (np.diff(js) == 1).all()))
        for x in ks.nodes:
            ke, n0, n = int(x.k[e]), x.n_start, x.n
            ncol, S = ke // BLK, n // SUPER
            eo = int(x.expert_off[e])
            cb = x.buf[eo: eo + n * ke // 2].reshape(S, ncol, 4, CODE_ROWS, 64)   # [super, col, g, j, t]
            src = cb[:, cols].transpose(1, 3, 0, 2, 4)                              # [nb, j, super, g, t]
            so = eo + _align64(n * ke // 2)
            sc = x.buf[so: so + ncol * n].reshape(ncol, n)[cols]                   # [nb, n]
            if run:
                j0 = int(js[0])
                d = dst_c[j0: j0 + nb, :, n0: n0 + n]                                 # a view (basic slicing)
                s0, s1, s2 = d.strides
                v = as_strided(d, shape=(nb, CODE_ROWS, S, 4, 64), strides=(s0, s1, SUPER * s2, 64 * s2, s2))
                v[...] = src
                dst_s[j0: j0 + nb, 0, n0: n0 + n] = sc
            else:
                dst_c[js, :, n0: n0 + n] = src.reshape(nb, CODE_ROWS, n)
                dst_s[js, 0, n0: n0 + n] = sc
        return nb * self.block_bytes(p)

    def blocks_np(self, layer: int, e: int, p: str, blks):
        """Same arrays as turn_replan.BlockReader.blocks_np: codes [nb, 16, N] u8, scales [nb, 1, N] u8."""
        nb = len(blks)
        c = np.empty((nb, CODE_ROWS, self.N[p]), np.uint8)
        s = np.empty((nb, 1, self.N[p]), np.uint8)
        self.gather(layer, e, p, blks, c, s, np.arange(nb))
        return c, s


def check_samples(reader: ColdSlabReader, layers, projs, per_key: int = 3, seed: int = 0) -> list:
    """Bounded self-check sample: per (layer, proj) one expert (rotating over the experts with cold blocks,
    so different layers check different experts) and up to `per_key` of its cold blocks (first, last,
    middle).  [(layer, e, p, [blocks])]."""
    out = []
    for i, (l, p) in enumerate((l, p) for l in layers for p in projs if reader.covers(l, p)):
        cols = reader.cols(l, p)
        es = np.nonzero((cols >= 0).any(1))[0]
        if not es.size:
            continue
        e = int(es[(i + seed) % es.size])
        bs = np.nonzero(cols[e] >= 0)[0]
        pick = sorted({int(bs[0]), int(bs[-1]), int(bs[bs.size // 2])})[:per_key]
        out.append((l, e, p, pick))
    return out


def compare(reader: ColdSlabReader, file_reader, samples) -> list:
    """Slab-extracted bytes vs the checkpoint reader for each sample; [(sample, what)] of the mismatches.
    file_reader: turn_replan.BlockReader (blocks_np, or blocks for readers without a numpy path)."""
    bad = []
    for l, e, p, bl in samples:
        c, s = reader.blocks_np(l, e, p, bl)
        ref = file_reader.blocks_np(l, e, p, bl) if hasattr(file_reader, "blocks_np") else None
        if ref is None:
            rc, rs = file_reader.blocks(l, e, p, bl)
            ref = (np.asarray(rc.cpu().numpy() if hasattr(rc, "cpu") else rc),
                   np.asarray(rs.cpu().numpy() if hasattr(rs, "cpu") else rs))
        if ref[0].shape != c.shape or not np.array_equal(ref[0], c):
            bad.append(((l, e, p, bl), "codes"))
        elif ref[1].shape != s.shape or not np.array_equal(ref[1], s):
            bad.append(((l, e, p, bl), "scales"))
    return bad
