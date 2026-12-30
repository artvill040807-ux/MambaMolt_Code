"""Share of the loss score captured when heads are picked by state energy (App. B.4).

usage: energy_vs_loss.py lg16_seq.npz out.csv
"""

import os, sys, time, numpy as np

SCORES, OUT = sys.argv[1], sys.argv[2]
NSEQ, SEQ = int(os.environ.get("EN_NSEQ", "16")), int(os.environ.get("EN_SEQ", "512"))
STRIDE = int(os.environ.get("EN_STRIDE", "32"))
RHI = 15


def loss_gain(path):
    Z = np.load(path)
    rk = [int(r) for r in Z["ranks"]]
    s = Z["s"].astype(np.float64)  # [seq, layer, head, rank]
    g = np.nan_to_num(s[..., rk.index(1)] - s[..., rk.index(RHI)], nan=0.0)  # FP16 overflow counts as 0
    tot = g.reshape(len(g), -1).sum(1)
    tot[tot == 0] = 1
    return np.median(g / tot[:, None, None], 0)  # [layer, head]


def collect_energy():
    import torch, granite_common as GC, ha_lossgrad as HL

    acc, cnt, order, step = {}, {}, {}, [0]
    orig = GC.Granite._ssu

    def ssu(self, *a, **kw):
        out = orig(self, *a, **kw)
        st = a[0] if a else kw["state"]
        l = order.setdefault(st.data_ptr(), len(order))  # layer index in call order
        if step[0] > 0 and step[0] % STRIDE == 0:  # skip t = 0 (one token, rank 1)
            sv2 = torch.linalg.svdvals(st.float().cpu()) ** 2  # [batch, heads, min(P, N)]
            tot = sv2.sum(-1).clamp_min(1e-30)
            cs = torch.cumsum(sv2, -1)
            g_abs = cs[..., RHI - 1] - cs[..., 0]  # energy recovered from rank 1 to rank 15
            t = torch.stack([g_abs / tot, g_abs], -1).sum(0).double()  # [heads, 2] (relative, absolute)
            acc[l] = t if l not in acc else acc[l] + t
            cnt[l] = cnt.get(l, 0) + st.shape[0]
        return out

    GC.Granite._ssu = ssu
    G = GC.Granite()
    G.set_method("dense", NSEQ)
    t0 = time.time()
    ids = HL.calib_tokens(G.tok, NSEQ, SEQ, "train", "pile").reshape(NSEQ, -1).to(GC.dev)
    G.begin()
    _, pkv = G.prefill(ids[:, :1])
    for t in range(1, ids.shape[1] - 1):
        step[0] = t
        G.step(ids[:, t : t + 1], pkv, t)
        if t % 64 == 0:
            print(f"[EG] token {t}/{ids.shape[1] - 2} | {time.time() - t0:.0f}s", flush=True)
    G.end()
    assert len(acc) == G.NL, f"{len(acc)} layers != {G.NL}"
    return np.concatenate([(acc[l] / cnt[l]).cpu().numpy() for l in range(G.NL)])  # [layers * heads, 2]


L = loss_gain(SCORES)
NL, H = L.shape
loss = L.reshape(-1)
if os.environ.get("ENERGY_CSV"):
    c = np.genfromtxt(os.environ["ENERGY_CSV"], delimiter=",", names=True)
    E = np.column_stack([c["energy_rel_gain"], c["energy_abs_gain"]])
else:
    E = collect_energy()
assert len(E) == len(loss), f"{len(E)} heads != {len(loss)} in {SCORES}"


def rank(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


n = len(loss)
k = int(round(0.2 * n))


def capture(score):
    return 100 * loss[np.argsort(-score, kind="stable")[:k]].sum() / loss.sum()


rng = np.random.default_rng(0)
rand = np.mean([100 * loss[rng.permutation(n)[:k]].sum() / loss.sum() for _ in range(1000)])
print(f"[EG] {n} heads, rank 1 -> {RHI}, top 20% = {k} heads")
print(f"  loss score  : captures {capture(loss):5.1f}%")
print(f"  random      : captures {rand:5.1f}%")
for name, j in (("abs energy", 1), ("rel energy", 0)):
    print(f"  {name}  : captures {capture(E[:, j]):5.1f}%  Spearman {spearman(E[:, j], loss):.2f}")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
np.savetxt(
    OUT,
    np.column_stack([np.repeat(np.arange(NL), H), np.tile(np.arange(H), NL), E[:, 0], E[:, 1], loss]),
    delimiter=",",
    header="layer,head,energy_rel_gain,energy_abs_gain,loss_gain",
    comments="",
    fmt=["%d", "%d", "%.6e", "%.6e", "%.6e"],
)
print(f"[EG] saved {OUT}")
