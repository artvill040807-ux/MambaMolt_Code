"""State and readout error of MambaMolt along one Dense decode (Fig. 8b).

The model decodes with its Dense state (BF16 weights). At every token the kernels of serving/ get the same inputs as the Dense update,
and an exact FP32 Dense recurrence is the reference. One WikiText-2 and one C4 sequence.
rows  <ranks>.<storage>[.<seed>]   ranks: uni4 (uniform rank 4), hrc4 (HRC, mean rank 4)
      storage: final (FP32 Sigma, U and V stochastically rounded to FP16), fp16 (all FP16, round to nearest), sr, sigma (one of the two)
      fixed128: rank-4 basis of the Dense state at token 128, always reported
env   MODEL, T, REC (tokens to report), ROWS, OUT, RESULTS; the kernel switches are set in scripts/fig8/run.sh
"""

import json, math, os, sys, time

HERE = os.path.dirname(os.path.realpath(__file__))
CODE = os.path.realpath(os.path.join(HERE, "..", "serving"))
sys.path[:0] = [HERE, CODE]
import numpy as np, torch, torch.nn.functional as F
import granite_common as GC

GC.USE_GRAPH = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(4)  # the first SVD runs on the CPU; more threads are slower on a busy machine
E = os.environ.get
T = int(E("T", "8192"))
REC = [t for t in map(int, E("REC", "144,512,1024,2048,4096,8192").split(",")) if t <= T]
ROWS = E("ROWS", "uni4.final,uni4.fp16").split(",")
RES = E("RESULTS", os.path.join(HERE, "..", "results"))
RANKS = {"uni4": "sweep/uni_nano9b_it.json#uni4", "hrc4": "sweep/shed_nano9b_it.json#shed4"}
STORE = {"final": (1, 1), "fp16": (0, 0), "sr": (0, 1), "sigma": (1, 0)}
OUT = E("OUT", "cmp.npz")


def kernels(s32, sr, seed):
    """A fresh copy of the serving modules; they read the storage switches when imported."""
    for k in [k for k, m in list(sys.modules.items()) if (getattr(m, "__file__", None) or "").startswith(CODE + "/")]:
        del sys.modules[k]
    os.environ.update(MOLT_S32=str(s32), MOLT_SR=str(sr), MOLT_SR_SEED=str(seed))
    import hr_dec, hr_store

    assert (hr_store.S32, hr_store.SR, hr_store.SEED) == (bool(s32), bool(sr), seed) and hr_dec.K3C and hr_dec.K3G
    return hr_dec, hr_store.SX


class Row:
    def __init__(s, name, L, b, NG):
        r, st, *seed = name.split(".")
        s.D, sx = kernels(*STORE[st], int(seed[0]) if seed else 0)
        path, key = os.path.join(RES, RANKS[r]).rsplit("#", 1)
        d = json.load(open(path))[key]
        ranks = [list(map(int, d[a])) for a in sorted(d, key=int)]
        s.t = s.D.HRTables(ranks, H=GC.H, P=GC.P, N=GC.N)
        s.dec = s.D.HRGroupDecoder(s.t, b, G=6, overlap=E("MOLT_OVERLAP") == "1", NG=NG)
        s.f = torch.zeros(L, b, s.t.RTMAX * (GC.P + GC.N + sx), device="cuda", dtype=torch.float16)
        s.y = torch.zeros(L, b, GC.H * GC.P, device="cuda")
        print(f"[CMP] {name}: mean rank {sum(map(sum, ranks)) / L / GC.H:.2f}", flush=True)


def svd(X, k=8, *a, **kw):  # the decode starts from one token, so the first truncation is exact (FP64)
    U, S, V = torch.linalg.svd(X.detach().double().cpu(), full_matrices=False)
    f = lambda z: z.float().contiguous().cuda()
    return f(U[..., :k].mT), f(S[..., :k]), f(V[..., :k, :])


layer_of, S, V128, rows, ERR, SF, now = {}, {}, {}, {}, {}, {}, [0]
ssu = GC.Granite._ssu


def update(self, *a, **kw):
    g = dict(zip(list(self._ssu_params), a))
    g.update(kw)
    state, t = g["state"], now[0]
    l = layer_of.setdefault(state.data_ptr(), len(layer_of))
    x, dt, A, B, C = (g[k] for k in ("x", "dt", "A", "B", "C"))
    b, h, p = x.shape
    first = l not in S
    if first:
        S[l] = state.float().clone()
    out = ssu(self, *a, **kw)
    dt = (dt[..., 0] if dt.dim() == 3 else dt).reshape(b, h).contiguous()
    A1 = A.float().reshape(h, -1)[:, 0].contiguous()
    db = g["dt_bias"].float().reshape(h, -1)
    assert g.get("dt_softplus") and bool((db == db[:, :1]).all())
    db, zero = db[:, 0].contiguous(), torch.zeros(h, device="cuda")
    NG = B.shape[1]
    if not rows:
        rows.update({n: Row(n, self.NL, b, NG) for n in ROWS})
        ERR.update({n: torch.zeros(T + 1, dtype=torch.float64, device="cuda") for n in ROWS + ["fixed128", "ref"]})
    idx = torch.arange(b, device="cuda", dtype=torch.int32)
    u = [z.reshape(b, -1).contiguous() for z in (x, B, C)]
    for r in rows.values():
        if first:
            r.D.hr_handoff(r.t, svd, S[l].contiguous(), idx.long(), r.f[l], l)
        r.dec.layer(l, r.f[l], idx, u[0], dt, db, A1, zero, u[1], u[2], r.y[l])
    s = F.softplus(dt.float() + db)
    k, q = (z.float().view(b, NG, GC.N).repeat_interleave(h // NG, 1) for z in (B, C))
    v = x.float() * s[..., None]
    S[l].mul_((s * A1).exp()[..., None, None]).add_(v[..., None] * k[..., None, :])
    o = (S[l] @ q[..., None])[..., 0]
    if t == 128:
        V128[l] = torch.linalg.svd(S[l].cpu(), full_matrices=False)[2][..., :4, :].contiguous().cuda()
    sq = lambda z: (z.double() ** 2).sum()
    ERR["ref"][t] += sq(o)
    for n, r in rows.items():
        ERR[n][t] += sq(r.y[l].view(b, h, p).double() - o.double())
    if l in V128:
        W = V128[l]
        ERR["fixed128"][t] += sq((S[l] @ (W.mT @ (W @ q[..., None])))[..., 0].double() - o.double())
    return out


@torch.inference_mode()
def record(t):
    torch.cuda.synchronize()
    idx = torch.arange(next(iter(S.values())).shape[0], device="cuda")
    n2 = lambda z: float((z.double() ** 2).sum())
    ref = sum(n2(z) for z in S.values())
    for n, r in rows.items():
        SF.setdefault(n, {})[t] = [
            sum(n2(r.D.hr_dense(r.t, r.f[l], idx, l).reshape(z.shape).double() - z.double()) for l, z in S.items()),
            ref,
        ]
    if V128:
        SF.setdefault("fixed128", {})[t] = [sum(n2(z @ V128[l].mT @ V128[l] - z) for l, z in S.items()), ref]


GC.Granite._ssu = update
G = GC.Granite()
G.set_method("dense", 2)
X = torch.cat([GC.load_tokens(G.tok, d, need=T + 1)[: T + 1].view(1, -1) for d in ("wiki", "c4")]).to(GC.dev)
print(f"[CMP] T={T} rows={ROWS}", flush=True)
t0 = time.time()
with torch.no_grad():
    G.begin()
    _, cache = G.prefill(X[:, :1])
    for t in range(1, T + 1):
        now[0] = t
        G.step(X[:, t : t + 1], cache, t)
        if t in REC:
            record(t)
            print(f"[CMP] token {t} ({time.time() - t0:.0f}s)", flush=True)
    G.end()
err = {n: v.cpu().numpy() for n, v in ERR.items()}
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
np.savez_compressed(OUT, rec=np.array(REC), **err)
json.dump(SF, open(OUT.replace(".npz", "_state.json"), "w"), indent=1)
pct = lambda e, r: 100 * math.sqrt(e / max(r, 1e-300))
print("[CMP] relative state error % (||S - S_hat|| / ||S||, all layers and heads)")
for n, d in SF.items():
    print(f"[CMP]   {n:>16s}: " + "  ".join(f"{t}:{pct(*v):.2f}" for t, v in sorted(d.items())))
print(f"[CMP] relative readout error %, tokens 1-{T}: " + ", ".join(f"{n} {pct(err[n][1:].sum(), err['ref'][1:].sum()):.2f}" for n in ROWS))
bad = [n for n in ROWS if not np.isfinite(err[n]).all()]
print(f"[CMP] nan/inf: {bad or 'none'} | saved {OUT} | {time.time() - t0:.0f}s\n[CMP] DONE", flush=True)
