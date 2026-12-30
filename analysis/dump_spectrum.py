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
OUT = os.path.expanduser(f"spec_{NAME}_T{T}.npz")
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
if gdn:
    gmod = sys.modules[type(gdn[0]).__module__]
    for fn in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"):
        orig = getattr(gmod, fn, None)
        if callable(orig):
            def w(*a, _o=orig, **k):
                k["output_final_state"] = True; out = _o(*a, **k); seq.append(out[1][0].double()); return out
            setattr(gmod, fn, w); print("wrapped", fn, flush=True)

@torch.no_grad()
def mamba_state(m, zx):
    H, P, N, G = m.num_heads, m.head_dim, m.ssm_state_size, m.n_groups
    di, cd = H * P, H * P + 2 * G * N; dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.float(); b = m.conv1d.bias.float() if m.conv1d.bias is not None else None
    xBC = F.silu(F.conv1d(xBC.t()[None], w, b, padding=w.shape[-1] - 1, groups=cd)[0, :, :zx.shape[0]].t())
    x, Bm = xBC[:, :di].reshape(-1, H, P).double(), xBC[:, di:di + G * N].reshape(-1, G, N).double()
    dt = F.softplus(dt.double() + m.dt_bias.double())
    lim = getattr(m, "time_step_limit", (0.0, float("inf"))); dt = dt.clamp(lim[0], lim[1])
    A = -torch.exp(m.A_log.double()); cum = torch.cumsum(dt, 0); wgt = dt * torch.exp(A * (cum[-1] - cum))
    return torch.einsum("th,thp,thn->hpn", wgt, x, Bm.repeat_interleave(H // G, dim=1))

text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0][:T][None]
with torch.no_grad(): model(ids, use_cache=False)
if mix: st = torch.stack([mamba_state(m, buf[i]) for i, m in enumerate(mix)]); kind = "mamba2"
else:   assert len(seq) == len(gdn), (len(seq), len(gdn)); st = torch.stack(seq); kind = "gdn"
sv = torch.linalg.svdvals(st).float()
e = sv**2 / (sv**2).sum(-1, keepdim=True)
print(f"{NAME} [{kind}] state {tuple(st.shape)} | top1 median {e[..., 0].median():.4f} | top4 median {e[..., :4].sum(-1).median():.4f}", flush=True)
np.savez_compressed(OUT, sig=sv.numpy(), kind=kind, mid=MID, T=T, shape=np.array(st.shape))
print("saved", OUT, flush=True)
