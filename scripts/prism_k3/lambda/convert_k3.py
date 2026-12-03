#!/usr/bin/env python
"""compiled_plan_to_prism.py 를 수정하지 않고 Kimi-K3 preset만 주입해 실행하는 wrapper.
변환기 원본: sglang-orch/prism-lab/scripts/compiled_plan_to_prism.py (prism-orchestration @ 8d5cb52a7a)
"""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "sglang-orch/prism-lab/scripts/compiled_plan_to_prism.py")
spec = importlib.util.spec_from_file_location("c2p", SRC)
c2p = importlib.util.module_from_spec(spec); spec.loader.exec_module(c2p)
c2p.PRESETS["kimi_k3"] = dict(
    graph_id="kimi_k3", model_id="Kimi-K3", store="mxfp4",
    hidden_size=3584, intermediate_size=3072, num_layers=93, num_experts=896, top_k=16,
    gpu_kernel="gemv_worklist_mxfp4", cpu_kernel="kt_tile_k2_mxfp4",
    calib=os.path.join(HERE, "planner_in/db/sparsity/raw/kimi_k3_calib.pt"),
    calib_sha256="f8eacba24f009fb3d19011a0742e3c70011027b77a2ff8d6672a55c3cb053b51",
    lam=6.895919996396177,   # calib 자산의 lam0 (lam0_method=measured)
)
c2p.GRAPH_TO_LANE["kimi_k3"] = "kimi_k3"
c2p.main()
