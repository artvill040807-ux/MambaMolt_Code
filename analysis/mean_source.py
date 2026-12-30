# Where does the token-shared (mean) part of x_t, B_t come from? input / conv bias / SiLU
import os, sys, contextlib
for _b in ([] if os.environ.get("BLOCK", "1") == "0" else ["causal_conv1d", "causal_conv1d_cuda", "fla", "mamba_ssm", "selective_scan_cuda", "kernels"]):
    sys.modules[_b] = None
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", max(1, os.cpu_count() // 2))))
torch.cuda.default_stream = lambda *a, **k: None
torch.cuda.stream = lambda *a, **k: contextlib.nullcontext()
import transformers.utils.import_utils as iu, transformers.utils as tu
for n in ["is_flash_linear_attention_available", "is_causal_conv1d_available", "is_mamba_2_ssm_available", "is_mamba_ssm_available"]:
    for m in (iu, tu):
        if hasattr(m, n): setattr(m, n, lambda *a, **k: False)
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
MID = os.environ.get("MID", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"); T = int(os.environ.get("T", "2048"))
TAG = MID.split("/")[-1]
OUT = os.path.expanduser(f"msrc_{TAG}_T{T}.npz")
print("model", MID, "T", T, "threads", torch.get_num_threads(), flush=True)
tok = AutoTokenizer.from_pretrained(MID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
def _gated_rms(self, hidden_states, gate=None):
    x = hidden_states.float()
    if gate is not None: x = x * F.silu(gate.float())
    gs = getattr(self, "group_size", x.shape[-1]); eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-5))
    xs = x.reshape(*x.shape[:-1], -1, gs); xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)
    return (xs.reshape(x.shape) * self.weight.float()).to(hidden_states.dtype)
nfix = 0
for mm in model.modules():
    if "RMSNormGated" in type(mm).__name__ and type(mm).__module__.startswith("transformers_modules"):
        mm.forward = _gated_rms.__get__(mm); nfix += 1
print("gated RMSNorm -> torch:", nfix, flush=True)
mix = [m for m in model.modules() if hasattr(m, "A_log") and hasattr(m, "in_proj") and hasattr(m, "conv1d")]
m0 = mix[0]; H, P, N, G = m0.num_heads, m0.head_dim, m0.ssm_state_size, m0.n_groups
print(f"Mamba mixers {len(mix)} | H {H} P {P} N {N} G {G}", flush=True)
buf, hsh = {}, {}
def _hook(mod, inp, out, i):
    h = inp[0][0].double(); hm = h.mean(0)
    hsh[i] = float((hm ** 2).sum() / (h ** 2).sum(-1).mean())      # layer-input anisotropy (mean share)
    buf[i] = out[0].float()
for i, m in enumerate(mix):
    m.in_proj.register_forward_hook(lambda mod, inp, out, i=i: _hook(mod, inp, out, i))
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0]
torch.set_grad_enabled(False)
model(ids[:T][None], use_cache=False)
di, cd = H * P, H * P + 2 * G * N
t1 = lambda S: (lambda s: s[..., 0] / s.sum(-1))(torch.linalg.svdvals(S) ** 2)
st = lambda wg, xx, bb: torch.einsum("th,thp,thn->hpn", wg, xx, bb)
wmean = lambda M, wn: torch.einsum("th,thd->hd", wn, M)
def share(M, wn):   # weighted mean-energy share per head: |mu|^2 / E_w |m_t|^2
    return (wmean(M, wn) ** 2).sum(-1) / torch.einsum("th,thd->h", wn, M ** 2).clamp_min(1e-300)
cen = lambda M, wn: M - wmean(M, wn)[None]
STG = ["inproj", "conv", "z", "post"]
CF = ["real", "pre_silu", "no_bias", "bias_only", "centered_silu", "centered_lin"]
KEYS = [f"{v}_{s}" for v in ("x", "b") for s in STG] + CF
rows = {k: [] for k in KEYS}; lay = []
for li, m in enumerate(mix):
    zx = buf.pop(li).double()
    dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.double()
    bias = m.conv1d.bias.double() if m.conv1d.bias is not None else torch.zeros(cd, dtype=torch.float64)
    cnb = F.conv1d(xBC.t()[None], w, None, padding=w.shape[-1] - 1, groups=cd)[0, :, :T].t()
    z = cnb + bias
    d_ = F.softplus(dt + m.dt_bias.double()); lim = getattr(m, "time_step_limit", (0.0, float("inf"))); d_ = d_.clamp(lim[0], lim[1])
    A = -torch.exp(m.A_log.double()); cum = torch.cumsum(d_, 0); wgt = d_ * torch.exp(A * (cum[-1] - cum)); wn = wgt / wgt.sum(0)
    xb = lambda M: (M[:, :di].reshape(T, H, P), M[:, di:di + G * N].reshape(T, G, N).repeat_interleave(H // G, dim=1))
    S = {"inproj": xb(xBC), "conv": xb(cnb), "z": xb(z), "post": xb(F.silu(z))}
    for k, (xx, bb) in S.items():
        rows[f"x_{k}"].append(share(xx, wn)); rows[f"b_{k}"].append(share(bb, wn))
    (zx_, zb_), (cx, cb), (bx, bbias) = S["z"], S["conv"], xb(bias[None].expand(T, -1))
    XS = {"real": S["post"], "pre_silu": S["z"], "no_bias": xb(F.silu(cnb)),
          "bias_only": (F.silu(cen(cx, wn) + bx), F.silu(cen(cb, wn) + bbias)),
          "centered_silu": (F.silu(cen(zx_, wn)), F.silu(cen(zb_, wn))),
          "centered_lin": (cen(zx_, wn), cen(zb_, wn))}
    for k, (xx, bb) in XS.items(): rows[k].append(t1(st(wgt, xx, bb)))
    lay.append(np.full(H, li))
    print(f"[L{li}] h_mean {hsh[li]:.3f} | share x " + " ".join(f"{torch.nanmedian(rows['x_' + s][-1]).item():.3f}" for s in STG)
          + " | b " + " ".join(f"{torch.nanmedian(rows['b_' + s][-1]).item():.3f}" for s in STG)
          + " | top1 " + " ".join(f"{k} {torch.nanmedian(rows[k][-1]).item():.3f}" for k in CF), flush=True)
R = {k: torch.cat(v).numpy() for k, v in rows.items()}
np.savez(OUT, layer=np.concatenate(lay), h_mean=np.array([hsh[i] for i in range(len(mix))]), **R)
print(f"=== {TAG} summary (head median, {len(R['real'])} heads) ===")
print(f"layer-input mean share (layer median): {np.median([hsh[i] for i in range(len(mix))]):.3f}")
print("mean share   stage:  " + "  ".join(f"{s:>7}" for s in STG))
for v in ("x", "b"): print(f"             {v}:      " + "  ".join(f"{np.nanmedian(R[f'{v}_{s}']):7.3f}" for s in STG))
print("state top-1  " + "  ".join(f"{k} {np.nanmedian(R[k]):.3f}" for k in CF))
print("saved", OUT)
