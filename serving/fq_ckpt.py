"""Writes a BF16 checkpoint with NVFP4 fake-quantized weights: fq_ckpt.py SRC DST"""

import os, sys, json, glob, shutil, torch

os.environ.setdefault("WQ", "nvfp4")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import quant_backbone as QB
from safetensors.torch import load_file, save_file

src, dst = sys.argv[1].rstrip("/"), sys.argv[2]
os.makedirs(dst, exist_ok=True)
EX = tuple(QB.EXCLUDE) + tuple(x for x in os.environ.get("FQ_EXTRA_EXCLUDE", "").split(",") if x)
idx = json.load(open(f"{src}/model.safetensors.index.json"))
n_t = n_p = 0
for shard in sorted(set(idx["weight_map"].values())):
    sd = load_file(f"{src}/{shard}", device="cuda")
    for k, w in sd.items():
        if w.ndim >= 2 and w.is_floating_point() and not any(e in k for e in EX):
            sd[k] = QB.qdq_nvfp4(w.float()).to(w.dtype)
            n_t += 1
            n_p += w.numel()
    save_file({k: v.contiguous().cpu() for k, v in sd.items()}, f"{dst}/{shard}", metadata={"format": "pt"})
    print(f"[FQ] {shard} done", flush=True)
for f in glob.glob(f"{src}/*"):
    b = os.path.basename(f)
    if not b.endswith(".safetensors") and not os.path.isdir(f):
        shutil.copy(f, f"{dst}/{b}")
print(f"[FQ] {n_t} tensors, {n_p / 1e9:.2f}B params fake-quantized (excluded {EX}) -> {dst}", flush=True)

# check against the harness path (transformers model + quantize_weights)
if os.environ.get("FQ_CHECK", "1") == "0":
    sys.exit(0)
from transformers import AutoModelForCausalLM

m = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16, device_map="cuda")
QB.quantize_weights(m)
mine = {}
for shard in sorted(set(idx["weight_map"].values())):
    mine.update(load_file(f"{dst}/{shard}", device="cpu"))
worst, nchk = 0.0, 0
for name, p in m.named_parameters():
    k = (
        name
        if name in mine
        else next((c for c in (name.replace("model.", "", 1), "model." + name) if c in mine), None)
    )
    if k is None or p.ndim < 2:
        continue
    a, b = p.detach().float().cpu(), mine[k].float()
    if a.shape != b.shape and a.shape == b.transpose(-1, -2).shape:
        b = b.transpose(-1, -2)
    if a.shape != b.shape:
        print(f"[FQ-CHECK] shape differs {name} {tuple(a.shape)} vs ckpt {tuple(b.shape)}")
        worst = max(worst, 9e9)
        continue
    d = (a - b).abs().max().item()
    worst = max(worst, d)
    nchk += 1
print(
    f"[FQ-CHECK] {nchk} tensors compared with the harness model, max |diff| {worst:.3e} -> {'PASS' if worst == 0 else 'CHECK'}",
    flush=True,
)
