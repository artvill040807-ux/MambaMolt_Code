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
import os, contextlib, numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
torch.set_num_threads(max(1, os.cpu_count() // 2))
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
SILU_MIN, TAG = -0.27846, MID.split("/")[-1]
di, cd = H * P, H * P + 2 * G * N
SH, TOP = [], []
for li, m in enumerate(mix):
    zx = buf[li]
    dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.float(); bias = m.conv1d.bias.float() if m.conv1d.bias is not None else torch.zeros(cd)
    z = F.conv1d(xBC.t()[None], w, bias, padding=w.shape[-1] - 1, groups=cd)[0, :, :T].t()
    post = F.silu(z).double()
    zB = z[:, di:di + G * N].double().reshape(T, G, N); bB = post[:, di:di + G * N].reshape(T, G, N)
    mB, sB = bB.mean(0), bB.std(0)
    share = mB.norm(dim=1) ** 2 / (bB.norm(dim=2) ** 2).mean(0)
    stuck = ((mB - SILU_MIN).abs() < 0.01) & (sB < 0.02)
    est = ((mB ** 2) * stuck).sum(1) / (mB ** 2).sum(1)
    zm, zs = zB.mean(0), zB.std(0); bb = bias[di:di + G * N].double().reshape(G, N)
    f = lambda t: float(t[stuck].mean()) if stuck.any() else float("nan")
    x = post[:, :di].reshape(T, H, P)                                    # final state, closed form
    d_ = F.softplus(dt.double() + m.dt_bias.double())
    lim = getattr(m, "time_step_limit", (0.0, float("inf"))); d_ = d_.clamp(lim[0], lim[1])
    A = -torch.exp(m.A_log.double()); cum = torch.cumsum(d_, 0); wgt = d_ * torch.exp(A * (cum[-1] - cum))
    S = torch.einsum("th,thp,thn->hpn", wgt, x, bB.repeat_interleave(H // G, dim=1))
    sv = torch.linalg.svdvals(S) ** 2; top1 = float((sv[:, 0] / sv.sum(-1)).median())
    print(f"L{li:2d} | B common {float(share.median()):.3f} (min {float(share.min()):.3f}) | stuck {int(stuck.sum()):4d}/{G * N}"
          f" | stuck share {float(est.median()):.2f} | z {f(zm):+.2f} sd {f(zs):.2f} bias {f(bb):+.2f} | state top1 {top1:.4f}", flush=True)
    SH.append(float(share.median())); TOP.append(top1)
SH, TOP = np.array(SH), np.array(TOP)
print(f"[{TAG}] H {H} P {P} N {N} G {G} | layers B common > 0.9: {int((SH > 0.9).sum())}/{len(SH)}"
      f" | corr(B common, state top1) {np.corrcoef(SH, TOP)[0, 1]:.2f}")
np.savez_compressed(f"b_stuck_{TAG}_T{T}.npz", share=SH, top1=TOP)
