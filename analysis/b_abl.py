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
def share(p):                                   # p [T,G,N] -> shared fraction per group
    mu = p.mean(0); return mu.norm(dim=1) ** 2 / (p.norm(dim=2) ** 2).mean(0)
rows = []
for li, m in enumerate(mix):
    zx = buf[li]
    dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.float(); bs = m.conv1d.bias.float() if m.conv1d.bias is not None else torch.zeros(cd)
    cx = F.conv1d(xBC.t()[None], w, None, padding=w.shape[-1] - 1, groups=cd)[0, :, :T].t()[:, di:di + G * N].double()
    bb = bs[di:di + G * N].double(); mu = cx.mean(0)
    V = {"orig": cx + bb, "no_bias": cx, "no_inmean": cx - mu + bb, "neither": cx - mu}
    s = {k: float(share(F.silu(v).reshape(T, G, N)).median()) for k, v in V.items()}
    r = float(mu.norm() / bb.norm().clamp_min(1e-12))
    rows.append([s[k] for k in V] + [r])
    print(f"L{li:2d} | orig {s['orig']:.3f} | bias 0 {s['no_bias']:.3f} | input mean 0 {s['no_inmean']:.3f} | both 0 {s['neither']:.3f} | |mean conv(x)|/|bias| {r:.2f}", flush=True)
R = np.array(rows); med = np.median(R, 0)
print(f"[{TAG}] layer median | orig {med[0]:.3f} | bias 0 {med[1]:.3f} | input mean 0 {med[2]:.3f} | both 0 {med[3]:.3f} | |mean conv(x)|/|bias| {med[4]:.2f}", flush=True)
ref = f"b_stuck_{TAG}_T{T}.npz"
if os.path.exists(ref): print(f"[CHECK] max difference between the existing b_stuck and orig {np.abs(np.load(ref)['share'] - R[:, 0]).max():.2e}")
np.savez_compressed(f"b_abl_{TAG}_T{T}.npz", R=R)
