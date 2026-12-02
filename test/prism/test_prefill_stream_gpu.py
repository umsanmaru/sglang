"""GPU parity: long-prompt prefill stream (staged VRAM weights) vs in-place UVA reads.

Same kernels and same bytes, only the weight pointers differ, so the layer output must be
**bit-identical** for any input (not just exactly representable ones). Covers both cold slab
layouts (kt fp4 / kt tile4), side-stream on/off, M = 2048 and 8192 with multi-tile experts,
ring slots small enough to force several expert ranges per job, and a repeated forward
(ring reuse across forwards).
"""
import pytest
import torch

pytest.importorskip("kt_kernel", reason="kt_kernel required for the cold tier")
cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

import test_mxfp4_executor as T  # noqa: E402  (pytest puts this directory on sys.path)

MAX_M = 8192


def _executor(plan, kw, *, stream_buf=None, split_streams=False, min_m=16):
    from sglang.srt.layers.moe.prism.cold_backend import KtColdBackend
    from sglang.srt.layers.moe.prism.executor import PrismExecutor
    from sglang.srt.layers.moe.prism.numa import numa_node_count
    from sglang.srt.layers.moe.prism.prefill_stream import PrefillStreamer
    from sglang.srt.layers.moe.prism.resources import ExecutionResources, ResourceSpec
    from sglang.srt.layers.moe.prism.weights import prepare_layer_weights

    dev = torch.device("cuda")
    prepared = prepare_layer_weights(0, plan=plan, device=dev, **kw)
    cold = KtColdBackend(plan, max_tokens=MAX_M, num_numa_nodes=numa_node_count(),
                         cpuinfer_threads=4, gpu_view_device=dev)
    cold.load_layer(0, prepared.cold, prepared.thr)
    spec = ResourceSpec.from_plan(plan, max_tokens=MAX_M, device=dev)
    streamer = PrefillStreamer(dev, stream_buf) if stream_buf else None
    ex = PrismExecutor(plan, ExecutionResources(spec), cold, cold_gpu_min_m=16,
                       split_streams=split_streams, prefill_stream=streamer,
                       prefill_stream_min_m=min_m if streamer else None)
    ex.register_layer(0, prepared)
    return ex, streamer


def _skewed_inputs(m, seed, H, E, K):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(m, H, generator=g) / 4).to(torch.bfloat16)
    w = torch.rand(m, K, generator=g)
    p = torch.linspace(1, 6, E) ** 2
    ids = torch.stack([torch.multinomial(p, K, replacement=False, generator=g) for _ in range(m)])
    return x.cuda(), ids.cuda(), w.cuda()


CASES = {
    "kt_fp4": (lambda: T._plan3("gemv_worklist_mxfp4", "kt_amx_fp4"),
               lambda: T._fp4_weights(seed=81, exact=False), T.H, T.E, T.TOPK, 2 * 40 * 1024),
    "kt_tile4": (lambda: T._plan3_tile("gemv_worklist_mxfp4", "kt_tile_k2_mxfp4"),
                 lambda: T._fp4_weights_t(seed=82, exact=False),
                 T.DIMS_T["hidden_size"], T.DIMS_T["num_experts"], T.DIMS_T["top_k"], 2 * 320 * 1024),
}


@cuda_required
@pytest.mark.parametrize("layout", list(CASES))
@pytest.mark.parametrize("m", [2048, 8192])
@pytest.mark.parametrize("split", [False, True])
def test_stream_bit_identical_to_in_place(layout, m, split):
    plan_fn, w_fn, H, E, K, buf = CASES[layout]
    w13, w2, s13, s2 = w_fn()[:4]
    kw = dict(w13=w13, w2=w2, w13_scale=s13, w2_scale=s2)
    ref_ex, _ = _executor(plan_fn(), kw, split_streams=split)
    st_ex, st = _executor(plan_fn(), kw, stream_buf=buf, split_streams=split)
    keys = st._layer_jobs[0]
    assert any(len(v) > 1 for v in keys.values()), "slots should force several expert ranges"
    for rep in range(2):
        x, ids, w = _skewed_inputs(m, 90 + rep, H, E, K)
        a = ref_ex.run_layer(0, x, ids, w, swiglu_limit=10.0)
        before = st.bytes_staged
        b = st_ex.run_layer(0, x, ids, w, swiglu_limit=10.0)
        torch.cuda.synchronize()
        assert st.bytes_staged > before, "stream path was not taken"
        if not torch.equal(a, b):
            # diagnose which side is off against the CPU cold path (1-2 bf16 ulp from wmma accumulation)
            cpu = T._executor3(plan_fn(), kw, cold_gpu_min_m=None)
            c = torch.cat([cpu.run_layer(0, x[i:i + 64], ids[i:i + 64], w[i:i + 64], swiglu_limit=10.0)
                           for i in range(0, m, 64)])
            f = lambda p, q: (p.float() - q.float()).abs().max().item()
            rows = (a != b).any(1).nonzero().flatten().tolist()
            pytest.fail(f"rep {rep}: in-place vs stream max diff {f(a, b)}; in-place-vs-cpu {f(a, c)}, "
                        f"stream-vs-cpu {f(b, c)}; {len(rows)} rows differ, first {rows[:8]}")


@cuda_required
def test_stream_below_min_tokens_uses_in_place():
    plan_fn, w_fn, H, E, K, _ = CASES["kt_tile4"]
    w13, w2, s13, s2 = w_fn()[:4]
    ex, st = _executor(plan_fn(), dict(w13=w13, w2=w2, w13_scale=s13, w2_scale=s2),
                       stream_buf=1 << 20, min_m=4096)
    x, ids, w = _skewed_inputs(2048, 7, H, E, K)
    ex.run_layer(0, x, ids, w, swiglu_limit=10.0)
    torch.cuda.synchronize()
    assert st.bytes_staged == 0
