"""Flag-sync (kt cpu_backend/flag_sync.h) parity with the host-node path (GPU + kt AMX required).

FLAG_SYNC replaces the kt submit/sync host nodes of the graph path with two stream memops (doorbell write,
done wait) and a busy-polling coordinator thread that runs the same kt tasks inline. It must not change a
single bit: every test compares against the host-node (HOST_BLOCK) path with torch.equal.

  1. graph-safe path without capture (capture_mode toggle), several plan kinds and bs;
  2. real CUDA-graph capture + replay, several replays with fresh inputs, bs 1 and 4;
  3. two layers in one graph (consecutive doorbells of different sites) and many back-to-back replays
     (the protocol has no lost or stale doorbell), with eager prefill (queue path) in between;
  4. zero cold work (every routed expert masked off in kt): the coordinator still answers;
  5. turn re-plan: graph replay across a migration, flag-sync vs host nodes, bit-identical;
  6. site cache: warmups and recaptures do not grow the coordinator's site table.
"""

import os
import sys

import pytest
import torch

pytest.importorskip("kt_kernel", reason="kt_kernel required")
cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
sys.path.insert(0, os.path.dirname(__file__))

from test_executor import build_executor, make_inputs, make_plan, make_weights  # noqa: E402

from sglang.srt.layers.moe.prism.executor import CpuDispatch  # noqa: E402


def _has_flag_sync():
    from kt_kernel import kt_kernel_ext

    return hasattr(kt_kernel_ext.CPUInfer, "flag_sync_start")


flag_required = pytest.mark.skipif(not _has_flag_sync(), reason="kt_kernel without flag-sync")
pytestmark = [cuda_required, flag_required]


class _Toggle:
    def __init__(self):
        self.on = False

    def __call__(self) -> bool:
        return self.on


def _pair(kind, gpu_warm="torch_bmm", exact=False, **kw):
    """(host-node executor, flag-sync executor) over the same plan and weights, both graph-path capable."""
    plan = make_plan(kind, gpu_warm=gpu_warm)
    w13, w2 = make_weights(exact=exact)
    t_ref, t_flag = _Toggle(), _Toggle()
    ref = build_executor(plan, w13, w2, capture_mode_fn=t_ref, **kw)
    flag = build_executor(plan, w13, w2, capture_mode_fn=t_flag, flag_sync=True, **kw)
    return ref, t_ref, flag, t_flag


def _capture(ex, layers, x_buf, ids_buf, w_buf):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            for l in layers:
                ex.run_layer(l, x_buf, ids_buf, w_buf)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        h = x_buf
        for l in layers:
            h = ex.run_layer(l, h, ids_buf, w_buf)
    return g, h


@pytest.mark.parametrize("kind", ["mixed", "all_cold", "three_tier"])
@pytest.mark.parametrize("m", [1, 4])
def test_graph_path_flag_sync_matches_host_nodes(kind, m):
    ref, t_ref, flag, t_flag = _pair(kind)
    t_ref.on = t_flag.on = True
    for seed in (1, 2, 3):
        x, ids, w = make_inputs(m, seed=seed)
        a = ref.run_layer(0, x.cuda(), ids.cuda(), w.cuda()).cpu()
        b = flag.run_layer(0, x.cuda(), ids.cuda(), w.cuda()).cpu()
        assert torch.equal(a, b), f"{kind} m={m} seed={seed}: {(a.float() - b.float()).abs().max().item()}"
    st = flag._cold.cpuinfer.flag_stats()
    assert st[0] >= 6 and st[1] == 0, st          # served >= 2 phases x 3 calls, no errors


def test_eager_path_unchanged_with_flag_sync():
    """flag-sync is graph-path only: eager calls keep the host path and give the same bits."""
    ref, _, flag, _ = _pair("mixed")
    x, ids, w = make_inputs(1, seed=7)
    a = ref.run_layer(0, x.cuda(), ids.cuda(), w.cuda()).cpu()
    served0 = flag._cold.cpuinfer.flag_stats()[0]
    b = flag.run_layer(0, x.cuda(), ids.cuda(), w.cuda()).cpu()
    assert torch.equal(a, b)
    assert flag._cold.cpuinfer.flag_stats()[0] == served0


@pytest.mark.parametrize("kind,m,gpu_warm,exact", [("mixed", 1, "torch_bmm", False),
                                                  ("three_tier", 1, "torch_bmm", False),
                                                  ("three_tier", 4, "gemv_worklist", True)])
def test_capture_replay_flag_sync_matches_host_nodes(kind, m, gpu_warm, exact):
    ref, t_ref, flag, t_flag = _pair(kind, gpu_warm=gpu_warm, exact=exact)
    x0, ids0, w0 = make_inputs(m, seed=100, exact=exact)
    bufs_r = [t.cuda() for t in (x0, ids0, w0)]
    bufs_f = [t.cuda() for t in (x0, ids0, w0)]
    t_ref.on = t_flag.on = True
    g_r, out_r = _capture(ref, [0], *bufs_r)
    g_f, out_f = _capture(flag, [0], *bufs_f)
    for seed in (101, 102, 103):
        x, ids, w = make_inputs(m, seed=seed, exact=exact)
        for bufs in (bufs_r, bufs_f):
            for dst, src in zip(bufs, (x, ids, w)):
                dst.copy_(src.cuda())
        g_r.replay()
        g_f.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_r.cpu(), out_f.cpu()), f"seed {seed}"


def test_layer_twice_many_replays_with_eager_prefill_between():
    """The layer run twice in one graph -> doorbells site1, site2, site1, site2 per replay (a site is
    re-rung within the replay and across replays); 200 replays back to back and eager prefill calls (kt
    task-queue path) in between. A lost or stale doorbell would hang or give wrong bits."""
    ref, t_ref, flag, t_flag = _pair("mixed")
    x0, ids0, w0 = make_inputs(1, seed=5)
    br = [t.cuda() for t in (x0, ids0, w0)]
    bf = [t.cuda() for t in (x0, ids0, w0)]
    t_ref.on = t_flag.on = True
    g_r, out_r = _capture(ref, [0, 0], *br)
    g_f, out_f = _capture(flag, [0, 0], *bf)
    t_ref.on = t_flag.on = False
    for it in range(200):
        x, ids, w = make_inputs(1, seed=1000 + it)
        for bufs in (br, bf):
            for dst, src in zip(bufs, (x, ids, w)):
                dst.copy_(src.cuda())
        g_r.replay()
        g_f.replay()
        if it % 50 == 0:      # eager prefill through the queue path on the flag-sync executor
            xp, idp, wp = make_inputs(4, seed=it)
            pa = ref.run_layer(0, xp.cuda(), idp.cuda(), wp.cuda())
            pb = flag.run_layer(0, xp.cuda(), idp.cuda(), wp.cuda())
            assert torch.equal(pa.cpu(), pb.cpu())
        torch.cuda.synchronize()
        assert torch.equal(out_r.cpu(), out_f.cpu()), f"replay {it}"
    served, errors, sites = flag._cold.cpuinfer.flag_stats()
    assert errors == 0 and sites == 2, (served, errors, sites)


def test_zero_cold_work_layer():
    """Every routed expert masked off in kt (whole-expert skip): kt returns at once. Both paths must
    still produce the same (zero) cold partial, and the doorbell is still answered."""
    ref, t_ref, flag, t_flag = _pair("mixed")
    E = 8
    masks = []
    for ex in (ref, flag):
        m = torch.ones(E, dtype=torch.uint8).pin_memory()
        masks.append(m)                                    # kt reads it every call: keep it alive
        ex._cold.set_layer_gpu_experts_mask(0, m)
    x0, ids0, w0 = make_inputs(1, seed=11)
    br = [t.cuda() for t in (x0, ids0, w0)]
    bf = [t.cuda() for t in (x0, ids0, w0)]
    t_ref.on = t_flag.on = True
    g_r, out_r = _capture(ref, [0], *br)
    g_f, out_f = _capture(flag, [0], *bf)
    for _ in range(20):
        g_r.replay()
        g_f.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_r.cpu(), out_f.cpu())


def test_site_cache_bounded():
    """Warmups, a capture and a recapture of the same layer/bs reuse the two sites of that layer."""
    _, _, flag, t_flag = _pair("mixed")
    x0, ids0, w0 = make_inputs(1, seed=3)
    b = [t.cuda() for t in (x0, ids0, w0)]
    t_flag.on = True
    _capture(flag, [0], *b)
    _capture(flag, [0], *b)
    assert flag._cold.cpuinfer.flag_stats()[2] == 2
    assert all(isinstance(v, int) for v in flag._flag_sites.values())


def test_dispatch_selection():
    _, _, flag, t_flag = _pair("mixed")
    x, ids, w = make_inputs(1, seed=1)
    t_flag.on = True
    flow = flag._plan_flow(0, 1, 2, ids.cuda(), w.cuda(), torch.device("cuda"))
    assert flow.cpu_dispatch is CpuDispatch.FLAG_SYNC
    t_flag.on = False
    flow = flag._plan_flow(0, 1, 2, ids.cuda(), w.cuda(), torch.device("cuda"))
    assert flow.cpu_dispatch is CpuDispatch.HOST_BLOCK


def test_flag_sync_requires_running_coordinator():
    from sglang.srt.layers.moe.prism.executor import PrismExecutor
    from sglang.srt.layers.moe.prism.resources import ExecutionResources, ResourceSpec

    plan = make_plan("mixed")
    res = ExecutionResources(ResourceSpec.from_plan(plan, max_tokens=16, device=torch.device("cuda")))
    with pytest.raises(ValueError, match="flag-sync coordinator"):
        PrismExecutor(plan, res, None, flag_sync=True)


# ── turn re-plan ─────────────────────────────────────────────────────────

def test_turn_replan_migration_under_replay_flag_sync(tmp_path):
    """test_turn_replan_gpu.test_migration_under_cuda_graph_replay with both paths side by side: the
    flag-sync graph and the host-node graph give the same bits before and after each migration."""
    import test_turn_replan_gpu as tr

    import copy

    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
    from sglang.srt.layers.moe.prism.executor import PrismExecutor
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.resources import ExecutionResources, ResourceSpec
    from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

    w = tr._weights(seed=4)
    calib, cpath = tr._calib(tmp_path, 0.05)

    def executor(plan, flag_sync):       # tr._executor plus the flag-sync coordinator
        cal = copy.deepcopy(calib)
        cold = KtColdBackend(plan, max_tokens=tr.MAX_TOKENS, num_numa_nodes=numa_node_count(),
                             cpuinfer_threads=4)
        cold.keep_replan_index = True
        if flag_sync:
            cold.flag_sync_start(-1, 50000, 50)
        spec = ResourceSpec.from_plan(plan, max_tokens=tr.MAX_TOKENS, device=torch.device("cuda"))
        ex = PrismExecutor(plan, ExecutionResources(spec), cold, flag_sync=flag_sync,
                           force_graph_path=True)
        prepared = prepare_layer_weights(0, plan=plan, calib=cal, device=torch.device("cuda"), **w)
        cold.load_layer(0, prepared.cold, prepared.thr)
        ex.register_layer(0, prepared)
        return ex

    def build(flag_sync):
        ex = executor(tr._plan(tr.BASE, cpath), flag_sync)
        rp = tr._replanner(tmp_path, ex, w)
        tr._migrate(rp, (2,))
        x0, ids0, w0 = tr._inputs(1, 9)
        bufs = [x0.clone(), ids0.clone(), w0.clone()]
        for _ in range(2):
            ex.run_layer(0, *bufs, swiglu_limit=10.0)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = ex.run_layer(0, *bufs, swiglu_limit=10.0)
        return ex, rp, g, out, bufs

    ex_r, rp_r, g_r, out_r, b_r = build(False)
    ex_f, rp_f, g_f, out_f, b_f = build(True)

    def compare(seed0):
        for s in range(3):
            x, ids, wt = tr._inputs(1, seed0 + s)
            for bufs in (b_r, b_f):
                for dst, src in zip(bufs, (x, ids, wt)):
                    dst.copy_(src)
            g_r.replay()
            g_f.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_r.clone(), out_f.clone()), f"seed {seed0 + s}"

    compare(20)
    tr._migrate(rp_r, (4,))
    tr._migrate(rp_f, (4,))
    compare(30)
    assert ex_f._cold.cpuinfer.flag_stats()[1] == 0


def test_startup_probe_selects_flag_sync_on_a_capable_gpu():
    """Start-up (flag_sync_setup.py) on a real GPU: the probe passes, the coordinator is restarted with the
    chosen CPU, the monitor runs, and the chosen dispatch is flag_sync. (Written; needs a GPU to run.)"""
    from types import SimpleNamespace

    from kt_kernel import kt_kernel_ext

    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
    from sglang.srt.layers.moe.prism.runtime.flag_sync_setup import setup_flag_sync

    if not hasattr(kt_kernel_ext.CPUInfer, "flag_probe"):
        pytest.skip("kt_kernel without the flag-sync probe")
    cold = KtColdBackend.__new__(KtColdBackend)
    cold.cpuinfer = kt_kernel_ext.CPUInfer(4)
    cfg = SimpleNamespace(flag_sync_cpu=None, cpuinfer_threads=4, flag_sync_spin_us=20000,
                          flag_sync_sleep_us=50)
    st = setup_flag_sync(cold, cfg, torch.device("cuda"))
    try:
        assert st.dispatch == "flag_sync" and st.reason == ""
        assert cold.flag_sync_on and st.monitor is not None
        assert cold.cpuinfer.flag_stats()[1] == 0
    finally:
        if st.monitor is not None:
            st.monitor.stop()
        cold.flag_sync_stop()
