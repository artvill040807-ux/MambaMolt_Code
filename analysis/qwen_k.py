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
            REC.append(dict(key=ba[_pn[1]], l2=bool(ba.get("use_qk_l2norm_in_kernel", False)), S=out[1]))
            return out
        setattr(gmod, fn, w); print("wrapped", fn, pn[:9], flush=True)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0][:T][None]
with torch.no_grad(): model(ids, use_cache=False)
assert len(REC) == len(gdn), (len(REC), len(gdn))
SH, TOP = [], []
for li, r in enumerate(REC):
    k = r["key"][0].double()
    if k.shape[0] != T: k = k.transpose(0, 1)                         # -> (T, H, Dk)
    raw = k
    kn = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    mk = kn.mean(0); share = mk.norm(dim=-1) ** 2 / (kn.norm(dim=-1) ** 2).mean(0)
    mr, sr = raw.mean(0), raw.std(0)
    stuck = ((mr + 0.27846).abs() < 0.01) & (sr < 0.02)
    S = r["S"][0].double(); sv = torch.linalg.svdvals(S) ** 2; top1 = float((sv[:, 0] / sv.sum(-1)).median())
    if li == 0: print(f"key {tuple(k.shape)} l2_in_kernel={r['l2']} raw-norm median {float(raw.norm(dim=-1).median()):.3f} | state {tuple(S.shape)}", flush=True)
    print(f"L{li:2d} | key common {float(share.median()):.3f} (min {float(share.min()):.3f}) | stuck {int(stuck.sum()):4d}/{stuck.numel()} | state top1 {top1:.4f}", flush=True)
    SH.append(float(share.median())); TOP.append(top1)
SH, TOP = np.array(SH), np.array(TOP)
print(f"[{NAME}] layers key common > 0.9: {int((SH > 0.9).sum())}/{len(SH)} | median key common {np.median(SH):.2f} | median top1 {np.median(TOP):.4f} | corr {np.corrcoef(SH, TOP)[0, 1]:.2f}")
np.savez_compressed(f"qwen_k_{NAME}_T{T}.npz", share=SH, top1=TOP)
