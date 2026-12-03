"""실제 가중치 12-layer 검증용 자산: 12L 모델 디렉터리(safetensors symlink), 12L calib, 12L plan."""
import json, os, hashlib, shutil, glob, torch
H = os.path.expanduser("~/k3"); os.chdir(H)
dst = "modelcfg/Kimi-K3-12L-real"; os.makedirs(dst, exist_ok=True)
for f in os.listdir("modelcfg/Kimi-K3-12L"):
    if os.path.isfile(f"modelcfg/Kimi-K3-12L/{f}"): shutil.copy(f"modelcfg/Kimi-K3-12L/{f}", f"{dst}/{f}")
for f in glob.glob("ckpt/Kimi-K3/*.safetensors"):
    t = f"{dst}/{os.path.basename(f)}"
    if not os.path.lexists(t): os.symlink(os.path.realpath(f), t)
NL = 12
b = torch.load("planner_in/db/sparsity/raw/kimi_k3_calib.pt", map_location="cpu", weights_only=True)
for k, v in list(b.items()):
    if hasattr(v, "shape") and v.ndim >= 1 and v.shape[0] == 93: b[k] = v[:NL].clone()
b["NL"] = NL; b["moe_layers"] = [l for l in b["moe_layers"] if l < NL]
os.makedirs("assets/k3", exist_ok=True); cp = f"{H}/assets/k3/kimi_k3_calib_12L.pt"; torch.save(b, cp)
sha = hashlib.sha256(open(cp, "rb").read()).hexdigest()
p = json.load(open("plans/k3/kimi_k3_exp12gb_v6_block32_sp50.json"))
p["dims"]["num_layers"] = NL; p["model_id"] = "Kimi-K3-12L-real"
p["overrides"] = [o for o in p["overrides"] if o["layer"] < NL]
p["sparsity"]["calib"] = {"path": cp, "sha256": sha}
p["provenance"]["note"] = "12-layer slice of exp12gb_v6 for loader A/B test"
json.dump(p, open("plans/k3/test_12L_real.json", "w"), separators=(",", ":"))
print("ok", sha[:12], len(p["overrides"]))
