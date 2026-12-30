"""RWT calibration for a Mamba-2 model: P^1/2 and P^-1/2 of every head."""

import importlib, io, json, os, sys, time

os.environ.update(WQ='nvfp4', KVQ='0', DENSE_FP16='0', CGS2='0', REORTHO='0', PREFILL_Q='0')
import torch, torch.nn.functional as F, granite_common as GC
from huggingface_hub import hf_hub_download
from transformers import AutoConfig

torch.set_grad_enabled(False)
t0 = time.time()
OUT = sys.argv[1]
dv = 'cuda'


def pile(n):  # first n documents of the Pile validation set
    f = hf_hub_download(
        'monology/pile-uncopyrighted',
        'val.jsonl.zst',
        repo_type='dataset',
        revision='3be90335b66f24456a5d6659d9c8d208c0357119',
    )
    import zstandard

    s = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(f, 'rb')), encoding='utf-8')
    return [json.loads(next(s))['text'] for _ in range(n)]


G = GC.Granite()
mt = AutoConfig.from_pretrained(GC.MODEL).model_type
HM = importlib.import_module(f'transformers.models.{mt}.modeling_{mt}')
MX = [m for m in G.model.modules() if hasattr(m, 'A_log')]
L, m0 = len(MX), MX[0]
H, P, N, NG = m0.num_heads, m0.head_dim, m0.ssm_state_size, m0.n_groups
n, T = 8, 1024
ids = G.tok('\n\n'.join(pile(1000)), return_tensors='pt').input_ids[0]
X = torch.stack([ids[i * ((ids.numel() - T) // n) :][:T] for i in range(n)])
acc = torch.zeros(L, H, N, N, device=dv, dtype=torch.float64)
SCAN = HM.mamba2_chunk_scan
layer = [0]


def scan(x, dt, A, B, C, *a, **k):
    o = SCAN(x, dt, A, B, C, *a, **k)
    y = (o[0] if isinstance(o, tuple) else o).float().view(*x.shape)
    l = layer[0]
    layer[0] += 1
    b, T = x.shape[:2]
    assert tuple(k['dt_limit']) == (0.0, float('inf')) and k['dt_softplus'] and x.shape[2:] == (H, P)
    f = torch.exp(
        F.softplus(dt.float().reshape(b, T, H) + MX[l].dt_bias.float()) * -torch.exp(MX[l].A_log.float())
    )
    w = 1 / (y.pow(2).sum(-1) * N).clamp_min(1e-12)
    q = C.float().repeat_interleave(H // NG, 2)
    M = torch.zeros(b, H, N, N, device=dv)
    s = torch.zeros(b, H, N, N, device=dv)
    for t in range(T - 1, 0, -1):
        z = q[:, t]
        M = (M + (z * w[:, t, :, None])[..., :, None] * z[..., None, :]) * f[:, t, :, None, None] ** 2
        s += M
    acc[l] += s.sum(0).double() / T / n
    return o


HM.mamba2_chunk_scan = scan
for i in range(0, n, 2):
    layer[0] = 0
    G.model.base_model(X[i : i + 2].cuda(), use_cache=False)
    assert layer[0] == L


def halves(M, r=1e-3):  # mean diagonal 1, ridge, square roots; identity for empty heads
    M = (M + M.mT) / 2
    d = torch.diagonal(M, dim1=-2, dim2=-1).mean(-1)
    I = torch.eye(N, dtype=torch.float64)
    e = d < 1e-30
    Y = M / torch.where(e, 1.0, d)[..., None, None] + r * I
    Y[e] = I * (1 + r)
    w, V = torch.linalg.eigh(Y)
    w = w.clamp_min(r).sqrt()
    return (V * w[..., None, :]) @ V.mT, (V / w[..., None, :]) @ V.mT


assert torch.isfinite(acc).all()
Fw, Fi = [torch.stack(z) for z in zip(*[halves(acc[l].cpu()) for l in range(L)])]
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
torch.save({'F': Fw.float(), 'Fi': Fi.float(), 'ridge': 1e-3}, OUT)
print(
    f'[DONE] {OUT} | {tuple(Fw.shape)} | inverse error {(Fw @ Fi - torch.eye(N, dtype=torch.float64)).abs().max():.1e} | {time.time() - t0:.0f}s',
    flush=True,
)
