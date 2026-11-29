"""Offline analysis of served routing (route_stats.py dumps) against a prism plan. CPU only.

Two jobs, both feeding the decode-speed work (host memory bytes per token bound prism
decode when warm PCIe reads and cold CPU reads share the same memory bandwidth):

``coverage``  expected rows / host bytes per decode token per tier (hot / warm / cold) for a
              plan under a routing distribution (a route_stats dump, or the planner's
              sparsity DB). Tells how much of the executed work the static hot set really
              covers on a workload — e.g. the b22 plan under wiki vs SWE-bench routing, or
              a plan fitted on one set of turns evaluated on held-out turns.
``to-surv``   route counts (+ per-pair keep rates from an existing planner sparsity DB, or
              measured ones from mask_stats SURV) -> a SURV .pt that the planner's
              ``profiler.scripts.surv_to_sparsity`` turns into a sparsity DB, so
              ``search_dsv4_flash`` can re-place hot/warm/cold for the served workload.

Usage: ``python -m sglang.srt.layers.moe.prism.route_analysis {coverage,to-surv} -h``
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from typing import Optional

import numpy as np

from sglang.srt.layers.moe.prism.plan import Plan, Proj, Tier, parse_plan

PROJS = (Proj.GATE, Proj.UP, Proj.DOWN)
TIERS = (Tier.HOT, Tier.WARM, Tier.COLD)
_DB_PROJ = {Proj.GATE: "gate_proj", Proj.UP: "up_proj", Proj.DOWN: "down_proj"}
_SURV_KEY = {Proj.GATE: "g", Proj.UP: "u", Proj.DOWN: "d"}


def row_bytes(n_cols: int, store: str = "mxfp4") -> float:
    """Bytes of one K row of a store with N output columns."""
    if store == "mxfp4":            # codes N/2 + one E8M0 scale per 32 k rows
        return n_cols * (0.5 + 1.0 / 32.0)
    if store in ("fp8", "fp8pt"):
        return float(n_cols)
    return 2.0 * n_cols             # bf16


@dataclass
class TierRows:
    """rows[t, p] : int32 [L, E] row counts of tier t for projection p."""

    rows: np.ndarray                # [3 tiers, 3 projs, L, E]
    row_bytes: np.ndarray           # [3 projs]
    num_layers: int
    num_experts: int
    top_k: int

    def bytes_le(self, tier: Tier) -> np.ndarray:
        """Dense bytes of one tier per (layer, expert): [L, E]."""
        t = TIERS.index(tier)
        return np.tensordot(self.row_bytes, self.rows[t].astype(np.float64), axes=(0, 0))


def plan_tier_rows(plan: Plan, store: Optional[str] = None) -> TierRows:
    d = plan.dims
    L, E = d.num_layers, d.num_experts
    rows = np.zeros((3, 3, L, E), dtype=np.int32)
    for (l, e), ep in plan.experts.items():
        for pi, p in enumerate(PROJS):
            pp = ep.proj(p)
            for b in pp.bands:
                rows[TIERS.index(b.tier), pi, l, e] += b.end - b.start
    if store is None:
        store = "mxfp4" if "mxfp4" in plan.kernels.gpu_warm else (
            "fp8" if "fp8" in plan.kernels.gpu_warm else "bf16")
    rb = np.array([row_bytes(d.n_of(p), store) for p in PROJS])
    return TierRows(rows, rb, L, E, d.top_k)


# ── routing sources ─────────────────────────────────────────────────────────
def load_route_dump(path: str) -> dict:
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    out = dict(blob)
    out["route"] = np.asarray(blob["route"].numpy(), dtype=np.int64)
    if blob.get("trace") is not None:
        out["trace"] = np.asarray(blob["trace"].numpy(), dtype=np.int64)
    return out


def load_sparsity_db(path: str, num_layers: int, num_experts: int,
                     moe_block: str = "ffn") -> dict:
    """Planner sparsity DB -> {"freq": [L, E], "samples": [L, E], "q": {proj: [L, E, units]}}."""
    con = sqlite3.connect(path)
    try:
        cur = con.execute("select layer_id, column_probs, routing_freq, num_samples "
                          "from sparsity_profile")
        freq = np.zeros((num_layers, num_experts))
        samples = np.zeros((num_layers, num_experts), dtype=np.int64)
        q: dict = {}
        for layer_id, blob, rf, ns in cur:
            parts = layer_id.split(".")
            # model.layers.{L}.{block}.experts.{e}.{proj}
            if len(parts) != 7 or parts[3] != moe_block or parts[4] != "experts":
                continue
            l, e, pname = int(parts[2]), int(parts[5]), parts[6]
            proj = {v: k for k, v in _DB_PROJ.items()}.get(pname)
            if proj is None or l >= num_layers or e >= num_experts:
                continue
            probs = np.frombuffer(blob, dtype=np.float32)
            arr = q.setdefault(proj, np.zeros((num_layers, num_experts, probs.size), np.float32))
            arr[l, e] = probs
            if proj is Proj.GATE:
                freq[l, e] = rf
                samples[l, e] = ns
    finally:
        con.close()
    return {"freq": freq, "samples": samples, "q": q}


def route_freq(route: np.ndarray, top_k: int) -> np.ndarray:
    """[L, E] counts -> P(expert e runs for a decode token) (rows sum to top_k)."""
    tokens = route.sum(axis=1, keepdims=True) / float(top_k)
    return np.divide(route, tokens, out=np.zeros(route.shape), where=tokens > 0)


# ── coverage ────────────────────────────────────────────────────────────────
def tier_traffic(tr: TierRows, freq: np.ndarray, keep: Optional[np.ndarray] = None) -> dict:
    """Expected per-token rows and bytes per tier.

    freq: [L, E] P(expert runs per token). keep: [3 projs] or [3, L, E] fraction of rows the
    decode mask keeps on masked tiers (warm, cold); hot is dense. None = dense everywhere.
    """
    out = {}
    if keep is None:
        keep = np.ones(3)
    keep = np.asarray(keep, dtype=np.float64)
    if keep.ndim == 1:
        keep = keep[:, None, None]
    tot_rows = 0.0
    for ti, t in enumerate(TIERS):
        r = tr.rows[ti].astype(np.float64)                         # [3, L, E]
        rows = float((r * freq[None]).sum())
        dense_b = float((tr.row_bytes[:, None, None] * r * freq[None]).sum())
        k = 1.0 if t is Tier.HOT else keep
        live_b = float((tr.row_bytes[:, None, None] * r * freq[None] * k).sum())
        out[t.value] = {"rows": rows, "dense_bytes": dense_b, "live_bytes": live_b}
        tot_rows += rows
    for t in TIERS:
        out[t.value]["row_share"] = out[t.value]["rows"] / tot_rows if tot_rows else 0.0
    out["host_live_bytes"] = out["warm"]["live_bytes"] + out["cold"]["live_bytes"]
    return out


# ── SURV export ─────────────────────────────────────────────────────────────
def route_to_surv(route: np.ndarray, q: dict, meta: Optional[dict] = None) -> dict:
    """SURV dict (surv_to_sparsity format) from route counts and keep-given-routed rates q."""
    surv = {"route": route.astype(np.int64)}
    for p in PROJS:
        qp = np.clip(np.asarray(q[p], dtype=np.float64), 0.0, 1.0)
        surv[_SURV_KEY[p]] = np.rint(qp * route[:, :, None]).astype(np.int64)
    surv["meta"] = dict(meta or {})
    return surv


# ── expert pool assets ──────────────────────────────────────────────────────
def demote_hot(raw: dict) -> dict:
    """Plan JSON with every hot band relabelled warm (adjacent warm bands merged): the VRAM the
    static hot set used goes to the expert pool (expert_pool.py) instead."""
    import copy

    out = copy.deepcopy(raw)

    def fix(pp):
        bands = []
        for s0, s1, t in pp["bands"]:
            t = "warm" if t == "hot" else t
            if bands and bands[-1][2] == t and bands[-1][1] == s0:
                bands[-1][1] = s1
            else:
                bands.append([s0, s1, t])
        pp["bands"] = bands

    for ov in out.get("overrides", []):
        for p in ("gate", "up", "down"):
            if p in ov:
                fix(ov[p])
    if "default" in out:
        for p in ("gate", "up", "down"):
            if p in out["default"]:
                fix(out["default"][p])
    return out


def pool_asset(tr: TierRows, freq: np.ndarray, q: dict, f_floor: float = 3.052e-05) -> dict:
    """f_prior [L,E] and live_bytes [L,E] = host bytes a routed token reads for the expert's
    non-hot rows (per-pair keep rate x row bytes): the pool's benefit per routed token."""
    live = np.zeros(freq.shape)
    for pi, p in enumerate(PROJS):
        keep_rows = np.repeat(np.asarray(q[p], dtype=np.float64), 2, axis=2)   # pair -> 2 rows
        K = keep_rows.shape[2]
        # non-hot rows: everything minus hot rows; hot rows are the plan's hot band rows (the
        # pool plan has none) — approximate their keep as the expert mean
        frac_nonhot = 1.0 - tr.rows[0, pi] / float(K)
        live += keep_rows.sum(2) * frac_nonhot * tr.row_bytes[pi]
    return {"f_prior": np.maximum(freq, f_floor), "live_bytes": live}


# ── CLI ─────────────────────────────────────────────────────────────────────
def _keep_arg(s: Optional[str]) -> Optional[np.ndarray]:
    if not s:
        return None
    v = [float(x) for x in s.split(",")]
    return np.array(v * 3 if len(v) == 1 else v)


def _freq_from_args(args, plan: Plan) -> tuple[np.ndarray, str]:
    d = plan.dims
    if args.route:
        dump = load_route_dump(args.route)
        return route_freq(dump["route"], d.top_k), f"route:{args.route}"
    db = load_sparsity_db(args.db, d.num_layers, d.num_experts, args.moe_block)
    return db["freq"], f"db:{args.db}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coverage", help="per-tier rows/bytes per decode token")
    c.add_argument("--plan", required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--route", help="route_stats .pt dump")
    g.add_argument("--db", help="planner sparsity DB (routing_freq column)")
    c.add_argument("--keep", default=None,
                   help="masked-tier keep fraction gate,up,down, e.g. 0.53,0.53,0.47 "
                        "(measure it with mask_stats; default: dense, keep = 1)")
    c.add_argument("--host-gbps", type=float, default=None,
                   help="effective host memory GB/s for warm and cold together on this "
                        "machine; adds host_ms_per_token to the report when given")
    c.add_argument("--moe-block", default="ffn")

    s = sub.add_parser("to-surv", help="route counts (+ DB keep rates) -> SURV .pt")
    s.add_argument("--route", required=True)
    s.add_argument("--db", required=True, help="sparsity DB to take per-pair keep rates from")
    s.add_argument("--layers", type=int, required=True)
    s.add_argument("--experts", type=int, required=True)
    s.add_argument("--moe-block", default="ffn")
    s.add_argument("--out", required=True)

    dh = sub.add_parser("demote-hot", help="plan JSON with hot bands relabelled warm")
    dh.add_argument("--plan", required=True)
    dh.add_argument("--out", required=True)

    pa = sub.add_parser("pool-asset", help="expert pool prior/value asset (.pt)")
    pa.add_argument("--plan", required=True)
    pa.add_argument("--db", required=True)
    pa.add_argument("--moe-block", default="ffn")
    pa.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "demote-hot":
        raw = json.load(open(args.plan))
        json.dump(demote_hot(raw), open(args.out, "w"))
        print(json.dumps({"out": args.out}))
        return
    if args.cmd == "pool-asset":
        import torch

        plan = parse_plan(args.plan)
        d = plan.dims
        db = load_sparsity_db(args.db, d.num_layers, d.num_experts, args.moe_block)
        a = pool_asset(plan_tier_rows(plan), db["freq"], db["q"])
        torch.save({k: torch.from_numpy(v) for k, v in a.items()}, args.out)
        print(json.dumps({"out": args.out, "live_bytes_mean": float(a["live_bytes"].mean())}))
        return

    if args.cmd == "to-surv":
        import torch

        dump = load_route_dump(args.route)
        db = load_sparsity_db(args.db, args.layers, args.experts, args.moe_block)
        surv = route_to_surv(dump["route"], db["q"],
                             {"route_source": args.route, "keep_source": args.db,
                              "tokens": int(dump.get("tokens", 0))})
        out = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
               for k, v in surv.items()}
        torch.save(out, args.out)
        print(json.dumps({"out": args.out, "tokens": int(dump.get("tokens", 0))}))
        return

    plan = parse_plan(args.plan)
    tr = plan_tier_rows(plan)
    keep = _keep_arg(args.keep)
    if args.cmd == "coverage":
        freq, src = _freq_from_args(args, plan)
        rep = tier_traffic(tr, freq, keep)
        rep["source"] = src
        if args.host_gbps:
            rep["host_ms_per_token"] = rep["host_live_bytes"] / (args.host_gbps * 1e9) * 1e3
        print(json.dumps(rep, indent=1))
        return


if __name__ == "__main__":
    main()
