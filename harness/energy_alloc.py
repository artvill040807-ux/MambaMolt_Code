"""Rank allocation by state energy instead of the loss score (App. B.4).

usage: energy_alloc.py OUT_JSON      env: EN_NSEQ, EN_SEQ, EN_STRIDE, EN_BUDGET
"""

import os, sys, json, time, collections, torch, numpy as np
import granite_common as GC
import ha_lossgrad as HL

NSEQ, SEQ = int(os.environ.get("EN_NSEQ", "16")), int(os.environ.get("EN_SEQ", "512"))
STRIDE, BUD = int(os.environ.get("EN_STRIDE", "32")), int(os.environ.get("EN_BUDGET", "4"))
CANDS = [1, 2, 4, 8, 15]
OUT = os.path.expanduser(sys.argv[1])
KR, KA = f"energy_rel_b{BUD}", f"energy_abs_b{BUD}"
acc, cnt, order, step = {}, {}, {}, [0]
_orig = GC.Granite._ssu


def _ssu(self, *a, **kw):
    out = _orig(self, *a, **kw)
    st = a[0] if a else kw["state"]
    key = st.data_ptr()
    if key not in order:
        order[key] = len(order)
    l = order[key]
    if step[0] % STRIDE == 0:
        sv2 = torch.linalg.svdvals(st.float().cpu()) ** 2  # [batch, heads, min(P, N)]
        tot = sv2.sum(-1).clamp_min(1e-30)
        cs = torch.cumsum(sv2, -1)
        ab = torch.stack(
            [tot - cs[..., r - 1] for r in CANDS], -1
        )  # [batch, heads, 5] discarded energy (absolute)
        t = (
            torch.stack([ab / tot.unsqueeze(-1), ab], -1).sum(0).double()
        )  # [heads, 5, 2] (relative, absolute)
        acc[l] = t if l not in acc else acc[l] + t
        cnt[l] = cnt.get(l, 0) + st.shape[0]
    return out


GC.Granite._ssu = _ssu


def knap(C, Bd):  # per-layer knapsack: minimize sum of costs at total rank Bd * heads
    Hh = C.shape[0]
    W = Bd * Hh
    dp = np.full(W + 1, np.inf)
    dp[0] = 0
    ch = np.zeros((Hh, W + 1), int)
    for h in range(Hh):
        nd = np.full(W + 1, np.inf)
        for k, r in enumerate(CANDS):
            c = np.full(W + 1, np.inf)
            c[r:] = dp[: W + 1 - r] + C[h, k]
            m = c < nd
            nd[m] = c[m]
            ch[h][m] = k
        dp = nd
    w = int(np.argmin(dp))
    out = []
    for h in range(Hh - 1, -1, -1):
        out.append(CANDS[ch[h][w]])
        w -= out[-1]
    return out[::-1]


G = GC.Granite()
G.set_method("dense", NSEQ)
t0 = time.time()
ids = HL.calib_tokens(G.tok, NSEQ, SEQ, "train", "pile").reshape(NSEQ, -1).to(GC.dev)
G.begin()
lg, pkv = G.prefill(ids[:, :1])
for t in range(1, ids.shape[1] - 1):
    step[0] = t
    lg = G.step(ids[:, t : t + 1], pkv, t)
    if t % 64 == 0:
        print(f"[EN2] token {t}/{ids.shape[1] - 2} | {time.time() - t0:.0f}s", flush=True)
G.end()
assert len(acc) == G.NL, f"{len(acc)} layers != {G.NL}"
res = {}
for key, j in ((KR, 0), (KA, 1)):
    res[key] = {
        str(l): [int(x) for x in knap((acc[l][..., j] / cnt[l]).cpu().numpy(), BUD)] for l in range(G.NL)
    }
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"))
shf = None
if os.environ.get("SHED_REF"):
    path, k = os.environ["SHED_REF"].split("#")
    sh = json.load(open(path))[k]
    shl = [sh[x] for x in sorted(sh, key=int)] if isinstance(sh, dict) else list(sh)
    shf = [int(x) for row in shl for x in row]
for key in (KR, KA):
    v = [x for l in range(G.NL) for x in res[key][str(l)]]
    d = (
        f"{sum(a != b for a, b in zip(v, shf))}/{len(v)} heads differ from SHED_REF"
        if shf and len(shf) == len(v)
        else ""
    )
    print(
        f"[EN2] {key} | mean rank {sum(v)/len(v):.3f} | {dict(sorted(collections.Counter(v).items()))} {d}",
        flush=True,
    )
print(f"[EN2] saved {OUT} | {time.time() - t0:.0f}s", flush=True)
