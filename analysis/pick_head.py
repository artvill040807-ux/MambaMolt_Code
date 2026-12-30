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
import os, contextlib, numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
torch.set_num_threads(int(os.environ.get("NT", max(1, os.cpu_count() // 2))))
torch.cuda.default_stream = lambda *a, **k: None
torch.cuda.stream = lambda *a, **k: contextlib.nullcontext()
MID = os.environ.get("MID", "nvidia/NVIDIA-Nemotron-Nano-9B-v2")
T, NC = int(os.environ.get("T", "1024")), int(os.environ.get("NC", "1"))
print("threads", torch.get_num_threads(), flush=True)
tok = AutoTokenizer.from_pretrained(MID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
def _gated_rms(self, hidden_states, gate=None):
    x = hidden_states.float()
    if gate is not None: x = x * F.silu(gate.float())
    gs = getattr(self, "group_size", x.shape[-1]); eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-5))
    xs = x.reshape(*x.shape[:-1], -1, gs)
    xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)
    return (xs.reshape(x.shape) * self.weight.float()).to(hidden_states.dtype)
nfix = 0
for mm in model.modules():
    if "RMSNormGated" in type(mm).__name__ and type(mm).__module__.startswith("transformers_modules"):
        mm.forward = _gated_rms.__get__(mm); nfix += 1
print("gated RMSNorm -> torch:", nfix, flush=True)
mix = [m for m in model.modules() if hasattr(m, "A_log") and hasattr(m, "in_proj") and hasattr(m, "conv1d")]
m0 = mix[0]; H, P, N, G = m0.num_heads, m0.head_dim, m0.ssm_state_size, m0.n_groups
print(f"Mamba mixers {len(mix)} | H {H} P {P} N {N} G {G}", flush=True)
buf = {}
for i, m in enumerate(mix):
    m.in_proj.register_forward_hook(lambda mod, inp, out, i=i: buf.__setitem__(i, out[0].float()))
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0]
torch.set_grad_enabled(False)
model(ids[:T][None], use_cache=False)
TAG = MID.split("/")[-1]; di, cd = H * P, H * P + 2 * G * N
def topk(X, k): s = torch.linalg.svdvals(X) ** 2; return s[..., :k].sum(-1) / s.sum(-1)
def t1(S):
    s = torch.linalg.svdvals(S) ** 2; return s[..., 0] / s.sum(-1)
K, NPICK = int(os.environ.get("K", "64")), int(os.environ.get("NPICK", "3"))
def layer(li):
    m = mix[li]; zx = buf[li]; dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.float(); bias = m.conv1d.bias.float() if m.conv1d.bias is not None else None
    post = F.silu(F.conv1d(xBC.t()[None], w, bias, padding=w.shape[-1] - 1, groups=cd)[0, :, :T].t()).double()
    x, Bm = post[:, :di].reshape(T, H, P), post[:, di:di + G * N].reshape(T, G, N)
    d_ = F.softplus(dt.double() + m.dt_bias.double())
    lim = getattr(m, "time_step_limit", (0.0, float("inf"))); d_ = d_.clamp(lim[0], lim[1])
    A = -torch.exp(m.A_log.double()); cum = torch.cumsum(d_, 0)
    return x, Bm.repeat_interleave(H // G, dim=1), d_, A, cum
top = []
for li in range(len(mix)):
    x, Bh, d_, A, cum = layer(li)
    top.append(t1(torch.einsum("th,thp,thn->hpn", d_ * torch.exp(A * (cum[-1] - cum)), x, Bh)))
top = torch.cat(top).numpy(); med = np.median(top)
pick = np.argsort(np.abs(top - med))[:NPICK]
S0s, STs, As, Us, Bs, LH = [], [], [], [], [], []
for g in pick:
    li, h = int(g // H), int(g % H)
    x, Bh, d_, A, cum = layer(li)
    x, Bh, d_, A, cum = x[:, h], Bh[:, h], d_[:, h], A[h], cum[:, h]
    u = d_[:, None] * x
    ST = torch.einsum("t,tp,tn->pn", torch.exp(A * (cum[-1] - cum)), u, Bh)
    c0 = cum[T - K - 1]
    S0 = torch.einsum("t,tp,tn->pn", torch.exp(A * (c0 - cum[:T - K])), u[:T - K], Bh[:T - K])
    a = torch.exp(A * (cum[-1] - cum[T - K:]))
    cs = lambda M: float(np.median((M @ M.mean(0)) / (M.norm(dim=1) * M.mean(0).norm()).clamp_min(1e-30)))
    print(f"[{TAG}] pick L{li} H{h} | top1 {top[g]:.4f} (model median {med:.4f}) | cos to mean (last {K}): u {cs(u[T-K:]):.3f} b {cs(Bh[T-K:]):.3f}", flush=True)
    S0s.append(S0); STs.append(ST); As.append(a); Us.append(u[T - K:]); Bs.append(Bh[T - K:]); LH.append((li, h))
f32 = lambda L: torch.stack(L).float().numpy()
np.savez_compressed(f"writes_{TAG}_pick.npz", heads=np.array(LH), top1=top[pick], median=med, S0=f32(S0s), ST=f32(STs),
                    a=f32(As).T, u=f32(Us).transpose(1, 0, 2), b=f32(Bs).transpose(1, 0, 2))
print("saved", f"writes_{TAG}_pick.npz", flush=True)
