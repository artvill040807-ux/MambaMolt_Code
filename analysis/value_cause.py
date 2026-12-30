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
def sp(a, b):
    r = lambda z: np.argsort(np.argsort(z)).astype(float); return np.corrcoef(r(a), r(b))[0, 1]
st = lambda wg, xx, bb: torch.einsum("th,thp,thn->hpn", wg, xx, bb)
SMIN, TOL, KS = -0.27846, float(os.environ.get("TOL", "0.03")), float(os.environ.get("KS", "3"))
def chan(M, wn):                              # M (T,H,D), wn (T,H) normalized weights
    mu = torch.einsum("th,thd->hd", wn, M)
    sd = torch.einsum("th,thd->hd", wn, (M - mu[None]) ** 2).sqrt()
    stab = mu.abs() > KS * sd                 # steady across tokens
    bot = stab & ((mu - SMIN).abs() < TOL)    # pinned at SiLU minimum
    big = stab & ~bot                         # steady, not at the bottom
    e = mu ** 2; tot = e.sum(-1).clamp_min(1e-30)
    return mu, bot, big, (e * bot).sum(-1) / tot, (e * big).sum(-1) / tot
dmean = lambda M, mu, mask: M - mu[None] * mask[None]
COLS = ["real", "v_dm_bot", "v_dm_big", "v_dm_stab", "v_dm_all", "k_dm_stab", "k_dm_all",
        "v_nbot", "v_nbig", "v_sh_bot", "v_sh_big", "k_nbot", "k_nbig", "k_sh_bot", "k_sh_big"]
ALL = []
for li, m in enumerate(mix):
    zx = buf[li]; dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.float(); bias = m.conv1d.bias.float() if m.conv1d.bias is not None else None
    post = F.silu(F.conv1d(xBC.t()[None], w, bias, padding=w.shape[-1] - 1, groups=cd)[0, :, :T].t()).double()
    x, Bm = post[:, :di].reshape(T, H, P), post[:, di:di + G * N].reshape(T, G, N)
    d_ = F.softplus(dt.double() + m.dt_bias.double())
    lim = getattr(m, "time_step_limit", (0.0, float("inf"))); d_ = d_.clamp(lim[0], lim[1])
    A = -torch.exp(m.A_log.double()); cum = torch.cumsum(d_, 0); wgt = d_ * torch.exp(A * (cum[-1] - cum))
    Bh = Bm.repeat_interleave(H // G, dim=1)
    wn = wgt / wgt.sum(0)
    vmu, vbot, vbig, vsb, vsg = chan(x, wn)
    kmu, kbot, kbig, ksb, ksg = chan(Bh, wn)
    r = [t1(st(wgt, x, Bh)),
         t1(st(wgt, dmean(x, vmu, vbot), Bh)), t1(st(wgt, dmean(x, vmu, vbig), Bh)),
         t1(st(wgt, dmean(x, vmu, vbot | vbig), Bh)), t1(st(wgt, x - vmu[None], Bh)),
         t1(st(wgt, x, dmean(Bh, kmu, kbot | kbig))), t1(st(wgt, x, Bh - kmu[None])),
         vbot.sum(-1), vbig.sum(-1), vsb, vsg, kbot.sum(-1), kbig.sum(-1), ksb, ksg]
    L = torch.stack([z.double() for z in r], 1).numpy(); ALL.append(L); md = np.median(L, 0)
    print(f"L{li:2d} | real {md[0]:.3f} | v-dm bot {md[1]:.3f} big {md[2]:.3f} stab {md[3]:.3f} all {md[4]:.3f}"
          f" | k-dm stab {md[5]:.3f} all {md[6]:.3f} | v nbot {L[:,7].mean():.1f} nbig {L[:,8].mean():.1f}"
          f" | k nbot {L[:,11].mean():.1f} nbig {L[:,12].mean():.1f}", flush=True)
ALL = np.concatenate(ALL); md = np.median(ALL, 0); mn = ALL.mean(0)
expl = lambda c: np.median((ALL[:, 0] - ALL[:, c]) / np.clip(ALL[:, 0] - ALL[:, 4], 1e-9, None))
print(f"[{TAG}] heads {len(ALL)} | P {P} N {N} | KS {KS} TOL {TOL}")
print(f"[{TAG}] state top1: real {md[0]:.3f} | value demean bot {md[1]:.3f} big {md[2]:.3f} stab {md[3]:.3f} all {md[4]:.3f}"
      f" | key demean stab {md[5]:.3f} all {md[6]:.3f}")
print(f"[{TAG}] value channels/head: bot {mn[7]:.2f} big {mn[8]:.2f} (heads with any: bot {np.mean(ALL[:,7]>0):.2f} big {np.mean(ALL[:,8]>0):.2f})"
      f" | share of mean-dir energy: bot {md[9]:.3f} big {md[10]:.3f}")
print(f"[{TAG}] key channels/head:   bot {mn[11]:.2f} big {mn[12]:.2f} (heads with any: bot {np.mean(ALL[:,11]>0):.2f} big {np.mean(ALL[:,12]>0):.2f})"
      f" | share of mean-dir energy: bot {md[13]:.3f} big {md[14]:.3f}")
print(f"[{TAG}] value drop explained by stable channels (median over heads): bot {expl(1):.2f} big {expl(2):.2f} stab {expl(3):.2f}")
print(f"[{TAG}] Spearman with real top1: value stable share {sp(ALL[:,9] + ALL[:,10], ALL[:,0]):.2f} | key stable share {sp(ALL[:,13] + ALL[:,14], ALL[:,0]):.2f}")
np.savez_compressed(f"value_cause_{TAG}_T{T}.npz", ALL=ALL, cols=np.array(COLS))
