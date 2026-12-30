# Final-state singular values per head (CPU). Mamba-2: closed form from in_proj; GDN: final recurrent state.
import os, sys, contextlib
for _b in ([] if os.environ.get("BLOCK", "1") == "0" else ["causal_conv1d", "causal_conv1d_cuda", "fla", "mamba_ssm", "selective_scan_cuda", "kernels"]):
    sys.modules[_b] = None                      # pretend GPU-only packages are not installed -> pure torch paths
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", max(1, os.cpu_count() // 2))))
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
            bb = _s.bind_partial(*a, **k); bb.apply_defaults(); ba = bb.arguments; out = _o(*a, **k)
            REC.append(dict(key=ba[_pn[1]], value=ba[_pn[2]], g=ba[_pn[3]], beta=ba[_pn[4]],
                            l2=bool(ba.get("use_qk_l2norm_in_kernel", False)), S=out[1])); return out
        setattr(gmod, fn, w); print("wrapped", fn, pn, flush=True)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0][:T][None]
with torch.no_grad(): model(ids, use_cache=False)
assert len(REC) == len(gdn), (len(REC), len(gdn))
def TH(x):
    x = x[0].double(); return x if x.shape[0] == T else x.transpose(0, 1)
def l2(x): return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
def topk(X, k): s = torch.linalg.svdvals(X) ** 2; return s[..., :k].sum(-1) / s.sum(-1)
def t1(S): s = torch.linalg.svdvals(S) ** 2; return s[..., 0] / s.sum(-1)
gen = torch.Generator().manual_seed(0)
def rnd(M):
    Rr = torch.randn(M.shape, generator=gen, dtype=M.dtype)
    return Rr * (M.norm(dim=-1, keepdim=True) / Rr.norm(dim=-1, keepdim=True).clamp_min(1e-12))
def run(k, v, g, b):                          # gated delta rule, k unit-norm (T,H,Dk), v (T,H,Dv), g,b (T,H) -> S (H,Dk,Dv)
    S = torch.zeros(k.shape[1], k.shape[2], v.shape[2], dtype=torch.float64)
    for t in range(T):
        S = S * torch.exp(g[t])[:, None, None]
        mem = torch.einsum("hk,hkv->hv", k[t], S)
        S = S + k[t][:, :, None] * ((v[t] - mem) * b[t][:, None])[:, None, :]
    return S
def srank(a): return np.argsort(np.argsort(a)).astype(float)
def sp(a, b): return np.corrcoef(srank(a), srank(b))[0, 1]
LI, HD, K = int(os.environ.get("LAYER", "19")), int(os.environ.get("HEAD", "16")), 64
r_ = REC[LI]; k, v, g, b = TH(r_["key"]), TH(r_["value"]), TH(r_["g"]), TH(r_["beta"]); k = l2(k)
k, v, g, b = k[:, HD], v[:, HD], g[:, HD], b[:, HD]
def run_rec(g_):                                  # one head, records written part r_t = v_t - S k_t for the last K tokens
    S = torch.zeros(k.shape[1], v.shape[1], dtype=torch.float64); R = []
    for t in range(T):
        S = S * torch.exp(g_[t]); res = v[t] - k[t] @ S
        if t >= T - K: R.append(res)
        S = S + torch.outer(k[t], res * b[t])
    return S, torch.stack(R)
S1, R1 = run_rec(g); S0, R0 = run_rec(torch.zeros_like(g))
vv = v[T - K:]; vm = vv.mean(0)
cosm = lambda M: float(np.median((M @ M.mean(0)) / (M.norm(dim=1) * M.mean(0).norm()).clamp_min(1e-30)))
for nm, R in (("forgetting", R1), ("no forgetting", R0)):
    rm = R.mean(0)
    print(f"[{nm}] written cos to mean {cosm(R):.3f} | cos(mean r, mean v) {float(rm @ vm / rm.norm() / vm.norm()):.3f} | "
          f"|mean r|/|mean v| {float(rm.norm() / vm.norm()):.3f} | |r|/|v| {float(R.norm(dim=1).mean() / vv.norm(dim=1).mean()):.3f}", flush=True)
print("[top1] forgetting", float(t1(S1[None])[0]), "| no forgetting", float(t1(S0[None])[0]), flush=True)
np.savez_compressed(f"writes_{NAME}_L{LI}H{HD}_nf.npz", r=R1.float().numpy(), r_nf=R0.float().numpy(),
                    S=S1.T.float().numpy(), S_nf=S0.T.float().numpy())
print("saved", f"writes_{NAME}_L{LI}H{HD}_nf.npz", flush=True)
