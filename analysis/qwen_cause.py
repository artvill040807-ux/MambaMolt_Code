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
ALL = []
for li, r in enumerate(REC):
    k, v, g, b = TH(r["key"]), TH(r["value"]), TH(r["g"]), TH(r["beta"])
    if r["l2"] or li == 0: k = l2(k)
    S = run(k, v, g, b)
    if li == 0:
        Sc = r["S"][0].double(); print("l2", r["l2"], "| recon rel err", float((S - Sc).norm() / Sc.norm()), "| shapes", tuple(k.shape), tuple(v.shape), flush=True)
    s_real = t1(S); s_nodec = t1(run(k, v, torch.zeros_like(g), b))
    s_rkey = t1(run(l2(rnd(k)), v, g, b)); s_rval = t1(run(k, rnd(v), g, b))
    cg = torch.cumsum(g, 0); wgt = torch.exp(cg[-1] - cg)
    neff = wgt.sum(0) ** 2 / (wgt ** 2).sum(0)
    kw = topk((wgt[:, :, None] * k).transpose(0, 1), 1); vw = topk((wgt[:, :, None] * v).transpose(0, 1), 1)
    L = torch.stack([s_real, s_nodec, s_rkey, s_rval, neff, kw, vw], 1).numpy(); ALL.append(L); md = np.median(L, 0)
    print(f"L{li:2d} | state top1 {md[0]:.3f} | no-decay {md[1]:.3f} | rand-key {md[2]:.3f} | rand-val {md[3]:.3f}"
          f" | N_eff {md[4]:7.1f} | wtd key top1 {md[5]:.3f} | wtd val top1 {md[6]:.3f}", flush=True)
ALL = np.concatenate(ALL); md = np.median(ALL, 0)
print(f"[{NAME}] heads {len(ALL)} | median state top1 {md[0]:.3f} | no-decay {md[1]:.3f} | rand-key {md[2]:.3f} | rand-val {md[3]:.3f} | N_eff {md[4]:.1f}")
print(f"[{NAME}] Spearman with state top1 (over heads): -log N_eff {sp(-np.log(ALL[:, 4]), ALL[:, 0]):.2f} | wtd key top1 {sp(ALL[:, 5], ALL[:, 0]):.2f} | wtd val top1 {sp(ALL[:, 6], ALL[:, 0]):.2f}")
np.savez_compressed(f"rank_cause_{NAME}_T{T}.npz", ALL=ALL)
