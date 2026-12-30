import os, contextlib, numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
torch.set_num_threads(max(1, os.cpu_count() // 2))
torch.cuda.default_stream = lambda *a, **k: None
torch.cuda.stream = lambda *a, **k: contextlib.nullcontext()
MID = os.environ.get("MID", "nvidia/NVIDIA-Nemotron-Nano-9B-v2")
T, NC = int(os.environ.get("T", "1024")), int(os.environ.get("NC", "1"))
OUT = os.path.expanduser("nano_states_T" + str(T) + ".npz")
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
    if "RMSNormGated" in type(mm).__name__:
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

@torch.no_grad()
def state_of(m, zx):                                    # zx: (T, proj_dim) -> (H, P, N) float64
    di, cd = H * P, H * P + 2 * G * N
    dm = (zx.shape[-1] - 2 * di - 2 * G * N - H) // 2
    _, _, _, xBC, dt = torch.split(zx, [dm, dm, di, cd, H], dim=-1)
    w = m.conv1d.weight.float(); b = m.conv1d.bias.float() if m.conv1d.bias is not None else None
    xBC = F.conv1d(xBC.t()[None], w, b, padding=w.shape[-1] - 1, groups=cd)[0, :, :zx.shape[0]].t()
    xBC = F.silu(xBC)
    x, Bm = xBC[:, :di].reshape(-1, H, P).double(), xBC[:, di:di + G * N].reshape(-1, G, N).double()
    dt = F.softplus(dt.double() + m.dt_bias.double())
    lim = getattr(m, "time_step_limit", (0.0, float("inf"))); dt = dt.clamp(lim[0], lim[1])
    A = -torch.exp(m.A_log.double())
    cum = torch.cumsum(dt, 0); wgt = dt * torch.exp(A * (cum[-1] - cum))   # (T, H)
    Bh = Bm.repeat_interleave(H // G, dim=1)                              # (T, H, N)
    return torch.einsum("th,thp,thn->hpn", wgt, x, Bh)

S, R, Cn = [], [], []
for c in range(NC):
    buf.clear()
    with torch.no_grad(): model(ids[c * T:(c + 1) * T][None], use_cache=False)
    st = torch.stack([state_of(m, buf[i]) for i, m in enumerate(mix)])   # L, H, P, N
    U, sv, Vh = torch.linalg.svd(st, full_matrices=False)
    S.append(sv.float()); R.append(st.norm(dim=3).float()); Cn.append(st.norm(dim=2).float())
    if c == 0:
        U1, V1 = U[..., 0].float(), Vh[..., 0, :].float()
        pick = [0, len(mix) // 2, len(mix) - 2]; FULL = st[pick].half()
    e = (sv ** 2) / (sv ** 2).sum(-1, keepdim=True)
    print(f"chunk {c}: top1 energy median {e[..., 0].median():.4f}, top4 {e[..., :4].sum(-1).median():.4f}", flush=True)
np.savez_compressed(OUT, sig=torch.stack(S).numpy(), rown=torch.stack(R).half().numpy(), coln=torch.stack(Cn).half().numpy(),
                    u1=U1.numpy(), v1=V1.numpy(), full=FULL.numpy(), full_layers=np.array(pick), T=T)
print("saved", OUT, round(os.path.getsize(OUT) / 2**20, 1), "MiB", flush=True)
