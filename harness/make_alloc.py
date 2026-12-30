"""HRC allocations for different rank caps at mean rank 4 (Nano)."""

import json, sys, collections, numpy as np

R = "results"
d = np.load(f"{R}/robust_cap/nano9b_it/lg16_seq.npz")
print("[CAPA] npz keys", list(d.keys()))
s = np.nan_to_num(d["s"].astype(np.float64), nan=np.inf)
RK = [int(x) for x in d["ranks"]] if "ranks" in d else [1, 2, 4, 8, 11, 12, 13, 14, 15]
print(f"[CAPA] s shape {s.shape}, rank {RK}")
assert s.ndim == 4 and s.shape[-1] == len(RK), "unexpected shape -> stop"
S, L, H, _ = s.shape
den = s[..., RK.index(1)].sum(
    axis=2, keepdims=True
)  # [sequence, layer, 1]: rank-1 error sum per sequence and layer
E = np.median(s / den[..., None], axis=0)  # [layer, head, rank]


def knap(C, cands, Bd=4):
    Hh = C.shape[0]
    W = Bd * Hh
    dp = np.full(W + 1, np.inf)
    dp[0] = 0
    ch = np.zeros((Hh, W + 1), int)
    for h in range(Hh):
        nd = np.full(W + 1, np.inf)
        for k, r in enumerate(cands):
            c = np.full(W + 1, np.inf)
            c[r:] = dp[: W + 1 - r] + C[h, k]
            m = c < nd
            nd[m] = c[m]
            ch[h][m] = k
        dp = nd
    w = int(np.argmin(dp))
    out = []
    for h in range(Hh - 1, -1, -1):
        out.append(cands[ch[h][w]])
        w -= out[-1]
    return out[::-1]


res = {}
for c in (8, 11, 12, 13, 14, 15):
    cands = [1, 2, 4, 8] + ([c] if c != 8 else [])
    idx = [RK.index(r) for r in cands]
    res[f"c{c}"] = {str(l): knap(E[l][:, idx], cands) for l in range(L)}
    v = [x for l in range(L) for x in res[f"c{c}"][str(l)]]
    print(
        f"[CAPA] c{c} | mean rank {sum(v)/len(v):.3f} | distribution {dict(sorted(collections.Counter(v).items()))}"
    )
sh = json.load(open(f"{R}/sweep/shed_nano9b_it.json"))["shed4"]
a = [x for l in range(L) for x in res["c15"][str(l)]]
b = [x for l in sorted(sh, key=int) for x in sh[l]]
same = sum(p == q for p, q in zip(a, b))
print(f"[CAPA] check: my c15 vs shed4, identical heads {same}/{len(b)}")
if same != len(b):
    print("[CAPA] check failed -> allocation differs from the original procedure, stopping")
    sys.exit(1)
json.dump(res, open(f"{R}/cap_sweep/nano_cap_alloc.json", "w"))
print(f"[CAPA] saved {R}/cap_sweep/nano_cap_alloc.json")
