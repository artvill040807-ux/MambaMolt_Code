# Final-state singular values per head (CPU). Mamba-2: closed form from in_proj; GDN: final recurrent state.
import os, sys, contextlib
for _b in ([] if os.environ.get("BLOCK", "1") == "0" else ["causal_conv1d", "causal_conv1d_cuda", "fla", "mamba_ssm", "selective_scan_cuda", "kernels"]):
    sys.modules[_b] = None                      # pretend GPU-only packages are not installed -> pure torch paths
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(max(1, os.cpu_count() // 2))
torch.cuda.default_stream = lambda *a, **k: None
torch.cuda.stream = lambda *a, **k: contextlib.nullcontext()
import transformers.utils.import_utils as iu, transformers.utils as tu
for n in ["is_flash_linear_attention_available", "is_causal_conv1d_available", "is_mamba_2_ssm_available", "is_mamba_ssm_available"]:
    for m in (iu, tu):
        if hasattr(m, n): setattr(m, n, lambda *a, **k: False)
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from datasets import load_dataset
MID, NAME, T = os.environ["MID"], os.environ["NAME"], int(os.environ.get("T", "2048"))
tok = AutoTokenizer.from_pretrained(MID, trust_remote_code=True)
try: model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
except Exception as e: print("CausalLM load failed -> AutoModel:", repr(e)[:150]); model = AutoModel.from_pretrained(MID, torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
print(NAME, type(model).__name__, "threads", torch.get_num_threads(), flush=True)

def _gated_rms(self, hidden_states, gate=None):             # remote-code Mamba gated RMSNorm (mamba_ssm triton) -> torch
    x = hidden_states.float()
    if gate is not None: x = x * F.silu(gate.float())
    gs = getattr(self, "group_size", x.shape[-1]); eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-5))
    xs = x.reshape(*x.shape[:-1], -1, gs); xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)
    return (xs.reshape(x.shape) * self.weight.float()).to(hidden_states.dtype)
for mm in model.modules():
    if "RMSNormGated" in type(mm).__name__ and type(mm).__module__.startswith("transformers_modules"):
        mm.forward = _gated_rms.__get__(mm)

mix = [m for m in model.modules() if hasattr(m, "A_log") and hasattr(m, "in_proj") and hasattr(m, "conv1d") and hasattr(m, "ssm_state_size")]
gdn = [m for m in model.modules() if "GatedDeltaNet" in type(m).__name__]
print(f"Mamba-2 mixers {len(mix)} | GDN layers {len(gdn)}", flush=True)
buf, seq = {}, []
for i, m in enumerate(mix):
    m.in_proj.register_forward_hook(lambda mod, inp, out, i=i: buf.__setitem__(i, out[0].float()))
import inspect
gmod = sys.modules[type(gdn[0]).__module__]; REC = []
for fn in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"):
    orig = getattr(gmod, fn, None)
    if callable(orig):
        sig = inspect.signature(orig); pn = list(sig.parameters)
        def w(*a, _o=orig, _s=sig, _pn=pn, **k):
            k["output_final_state"] = True
            ba = _s.bind_partial(*a, **k).arguments; out = _o(*a, **k)
            REC.append(dict(key=ba[_pn[1]], g=ba[_pn[3]], S=out[1])); return out
        setattr(gmod, fn, w); print("wrapped", fn, pn[:5], flush=True)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0][:T][None]
with torch.no_grad(): model(ids, use_cache=False)
assert len(REC) == len(gdn), (len(REC), len(gdn))
def topk(X, k): s = torch.linalg.svdvals(X) ** 2; return s[..., :k].sum(-1) / s.sum(-1)
R = []
for li, r in enumerate(REC):
    k = r["key"][0].double(); g = r["g"][0].double()
    if k.shape[0] != T: k = k.transpose(0, 1)
    if g.shape[0] != T: g = g.transpose(0, 1)                                   # (T, H)
    if li == 0: print("key", tuple(k.shape), "g", tuple(g.shape), "g range", float(g.min()), float(g.max()), flush=True)
    kn = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)                     # (T, H, Dk)
    cg = torch.cumsum(g, 0); wgt = torch.exp(cg[-1] - cg)                      # decay left at the end
    Ku, Kw = kn.transpose(0, 1), (wgt[:, :, None] * kn).transpose(0, 1)
    S = r["S"][0].double()
    v = [topk(Ku, 1).median(), topk(Ku, 4).median(), topk(Kw, 1).median(), topk(Kw, 4).median(), topk(S, 1).median(), topk(S, 4).median()]
    v = [float(t) for t in v]; R.append(v)
    print(f"L{li:2d} | addr top1/top4 {v[0]:.3f}/{v[1]:.3f} | decay-wtd {v[2]:.3f}/{v[3]:.3f} | state top1/top4 {v[4]:.4f}/{v[5]:.4f}", flush=True)
R = np.array(R); c = lambda i, j: np.corrcoef(R[:, i], R[:, j])[0, 1]
print(f"[{NAME}] median addr top4 {np.median(R[:, 1]):.3f} (wtd {np.median(R[:, 3]):.3f}) | state top1 {np.median(R[:, 4]):.4f} top4 {np.median(R[:, 5]):.4f}"
      f" | corr top4: addr~state {c(1, 5):.2f}, wtd~state {c(3, 5):.2f} | corr top1: wtd~state {c(2, 4):.2f}")
np.savez_compressed(f"qwen_sub_{NAME}_T{T}.npz", R=R)
