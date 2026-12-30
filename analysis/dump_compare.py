# Singular values of weight matrices (one per kind, middle layer) and KV-cache K/V (per KV head, same 2,048 tokens). CPU only.
import os, sys, re, contextlib
BLOCK = os.environ.get("BLOCK", "1") != "0"
if BLOCK:
    for _b in ["causal_conv1d", "causal_conv1d_cuda", "fla", "mamba_ssm", "selective_scan_cuda", "kernels"]: sys.modules[_b] = None
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", "12")))
torch.cuda.default_stream = lambda *a, **k: None
torch.cuda.stream = lambda *a, **k: contextlib.nullcontext()
if BLOCK:
    import transformers.utils.import_utils as iu, transformers.utils as tu
    for n in ["is_flash_linear_attention_available", "is_causal_conv1d_available", "is_mamba_2_ssm_available", "is_mamba_ssm_available"]:
        for m in (iu, tu):
            if hasattr(m, n): setattr(m, n, lambda *a, **k: False)
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
MID, NAME, T = os.environ["MID"], os.environ["NAME"], int(os.environ.get("T", "2048"))
OUT = os.path.expanduser(f"cmp_{NAME}_T{T}.npz")
tok = AutoTokenizer.from_pretrained(MID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
def _gated_rms(self, hidden_states, gate=None):
    x = hidden_states.float()
    if gate is not None: x = x * F.silu(gate.float())
    gs = getattr(self, "group_size", x.shape[-1]); eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-5))
    xs = x.reshape(*x.shape[:-1], -1, gs); xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)
    return (xs.reshape(x.shape) * self.weight.float()).to(hidden_states.dtype)
for mm in model.modules():
    if "RMSNormGated" in type(mm).__name__ and type(mm).__module__.startswith("transformers_modules"): mm.forward = _gated_rms.__get__(mm)
res = {}
# 1) weights: one matrix per kind (layer index removed), from the layer closest to the middle
cand = {}
for n, m in model.named_modules():
    if not isinstance(m, torch.nn.Linear) or "lm_head" in n or "embed" in n or re.search(r"experts\.(\d+)\.", n): continue
    g = re.search(r"layers\.(\d+)\.", n)
    if g: cand.setdefault(re.sub(r"layers\.\d+\.", "layers.*.", n), []).append((int(g.group(1)), n, m))
nl = 1 + max(i for v in cand.values() for i, _, _ in v)
for kind, v in cand.items():
    i, n, m = min(v, key=lambda t: abs(t[0] - nl // 2))
    res["w::" + n] = torch.linalg.svdvals(m.weight.detach().float()).numpy()
print(NAME, "weight kinds:", len(res), flush=True)
# 2) KV cache: hook k_proj / v_proj of every attention module
cfg = getattr(model.config, "text_config", model.config); nkv = getattr(cfg, "num_key_value_heads", None)
att = [(n, m) for n, m in model.named_modules() if isinstance(getattr(m, "k_proj", None), torch.nn.Linear) and isinstance(getattr(m, "v_proj", None), torch.nn.Linear)]
cap = {}
for n, m in att:
    for kv in ("k", "v"):
        getattr(m, kv + "_proj").register_forward_hook(lambda mod, i, o, key=f"{kv}::{n}": cap.__setitem__(key, o[0].float()))
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0][:T][None]
with torch.no_grad(): model(ids, use_cache=False)
hd = None
for key, X in cap.items():
    m = dict(att)[key.split("::", 1)[1]]; hd = getattr(m, "head_dim", None) or X.shape[-1] // nkv
    res[key] = torch.linalg.svdvals(X.reshape(X.shape[0], -1, hd).transpose(0, 1).double()).float().numpy()   # (n_kv, hd)
print(NAME, "attention layers:", len(att), "| KV matrices:", len(cap), "| head_dim", hd, flush=True)
np.savez_compressed(OUT, **res); print("saved", OUT, round(os.path.getsize(OUT) / 2**20, 1), "MiB", flush=True)
