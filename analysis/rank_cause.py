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
gen = torch.Generator().manual_seed(0)
def rnd(M):                                   # Gaussian with the same per-token norm (keeps sizes, kills direction)
    Rr = torch.randn(M.shape, generator=gen, dtype=M.dtype)
    return Rr * (M.norm(dim=-1, keepdim=True) / Rr.norm(dim=-1, keepdim=True).clamp_min(1e-12))
def t1(S):                                    # top-1 energy share per head
    s = torch.linalg.svdvals(S) ** 2; return s[..., 0] / s.sum(-1)
def srank(a):                                 # Spearman via ranks
    return np.argsort(np.argsort(a)).astype(float)
def sp(a, b): return np.corrcoef(srank(a), srank(b))[0, 1]
st = lambda wg, xx, bb: torch.einsum("th,thp,thn->hpn", wg, xx, bb)
ALL = []
for li, m in enumerate(mix):
    zx = buf[li]; dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.float(); bias = m.conv1d.bias.float() if m.conv1d.bias is not None else None
    post = F.silu(F.conv1d(xBC.t()[None], w, bias, padding=w.shape[-1] - 1, groups=cd)[0, :, :T].t()).double()
    x, Bm = post[:, :di].reshape(T, H, P), post[:, di:di + G * N].reshape(T, G, N)
    d_ = F.softplus(dt.double() + m.dt_bias.double())
    lim = getattr(m, "time_step_limit", (0.0, float("inf"))); d_ = d_.clamp(lim[0], lim[1])
    A = -torch.exp(m.A_log.double()); cum = torch.cumsum(d_, 0); wgt = d_ * torch.exp(A * (cum[-1] - cum))   # (T, H)
    Bh = Bm.repeat_interleave(H // G, dim=1)                                                                 # (T, H, N)
    s_real = t1(st(wgt, x, Bh))
    s_nodec = t1(st(d_, x, Bh))               # remove decay (every token kept with its dt)
    s_rkey = t1(st(wgt, x, rnd(Bh)))          # random key directions
    s_rval = t1(st(wgt, rnd(x), Bh))          # random value directions
    neff = wgt.sum(0) ** 2 / (wgt ** 2).sum(0)
    kw = topk((wgt[:, :, None] * Bh).transpose(0, 1), 1)
    vw = topk((wgt[:, :, None] * x).transpose(0, 1), 1)
    L = torch.stack([s_real, s_nodec, s_rkey, s_rval, neff, kw, vw], 1).numpy()                            # (H, 7)
    ALL.append(L); md = np.median(L, 0)
    print(f"L{li:2d} | state top1 {md[0]:.3f} | no-decay {md[1]:.3f} | rand-key {md[2]:.3f} | rand-val {md[3]:.3f}"
          f" | N_eff {md[4]:7.1f} | wtd key top1 {md[5]:.3f} | wtd val top1 {md[6]:.3f}", flush=True)
ALL = np.concatenate(ALL); md = np.median(ALL, 0)
print(f"[{TAG}] heads {len(ALL)} | median state top1 {md[0]:.3f} | no-decay {md[1]:.3f} | rand-key {md[2]:.3f} | rand-val {md[3]:.3f} | N_eff {md[4]:.1f}")
print(f"[{TAG}] Spearman with state top1 (over heads): -log N_eff {sp(-np.log(ALL[:, 4]), ALL[:, 0]):.2f} | wtd key top1 {sp(ALL[:, 5], ALL[:, 0]):.2f} | wtd val top1 {sp(ALL[:, 6], ALL[:, 0]):.2f}")
np.savez_compressed(f"rank_cause_{TAG}_T{T}.npz", ALL=ALL, cols=np.array(["real", "nodecay", "randkey", "randval", "neff", "wkey1", "wval1"]))
