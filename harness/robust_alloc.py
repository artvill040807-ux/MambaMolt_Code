"""Compares rules for aggregating the HRC scores over calibration texts.

usage: robust_alloc.py SEQ_NPZ CAP OUTDIR [REF_ALLOC_JSON]
"""

import sys, json, os, numpy as np

f, X, O = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ref = sys.argv[4] if len(sys.argv) > 4 else None
Z = np.load(f)
S = Z["s"].astype(np.float64)
ranks = [int(r) for r in Z["ranks"]]
ci = [j for j, r in enumerate(ranks) if r in (1, 2, 4, 8, X)]
cands = [ranks[j] for j in ci]
S = S[..., ci]
N, L, H, nc = S.shape
ix = {r: k for k, r in enumerate(cands)}
norm = lambda E: E / (
    E[..., :1].sum(2, keepdims=True) + 1e-300
)  # divide by the rank-1 error sum per sequence and layer -> equal weight per sequence
AGG = {
    "sum (current)": lambda E: E.sum(0),
    "norm-mean": lambda E: norm(E).mean(0),
    "norm-median": lambda E: np.median(norm(E), 0),
    "clip95": lambda E: np.minimum(E, np.quantile(E, 0.95, axis=0)).sum(0),
}


def knap(C, B):  # one layer: one rank per head, rank sum <= B*H, minimum total loss
    Hh = C.shape[0]
    W = B * Hh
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


alloc = lambda A, B: np.array([knap(A[l], B) for l in range(L)])
cost = lambda A, al: float(sum(A[l, h, ix[int(al[l, h])]] for l in range(L) for h in range(H)))
uni = lambda B: np.full((L, H), B)

# ① outlier diagnosis (rank 4)
e4 = S[..., ix[4]]
tot = np.sort(e4.sum((1, 2)))[::-1]
k5 = max(1, N // 20)
mx = (e4.max(0) / e4.sum(0).clip(1e-300)).ravel()
print(f"sequences {N} | layers {L} x heads {H} | candidate ranks {cands}")
print(
    f"outliers: top 5% of sequences ({k5}) hold {100 * tot[:k5].sum() / tot.sum():.0f}% of the total score | top sequence {100 * tot[0] / tot.sum():.0f}% "
    f"| median per-head share of the single largest sequence {100 * np.median(mx):.0f}% ({100 / N:.1f}% if evenly spread)"
)

if ref and os.path.exists(ref) and N >= 400:
    d = json.load(open(ref))[f"f15_lg16_b4L_c{X}_d0"]
    R = np.array([d[k] for k in sorted(d, key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))])
    print(
        f"check: sum + first 400 sequences vs stab n400 allocation agreement {100 * (alloc(S[:400].sum(0), 4) == R).mean():.1f}% (should be 100%)"
    )

# ② two disjoint halves (even / odd sequences)
h1, h2 = S[0::2], S[1::2]
for B in (4, 8):
    print(
        f"--- r{B} + HRC | {len(h1)} sequences per half | last column = loss measured on the other half, vs uniform r{B} (more negative is better)"
    )
    s1, s2 = h1.sum(0), h2.sum(0)
    u = (cost(s1, uni(B)) + cost(s2, uni(B))) / 2
    for name, ag in AGG.items():
        a1, a2 = alloc(ag(h1), B), alloc(ag(h2), B)
        agree = 100 * (a1 == a2).mean()
        held = (
            cost(s2, a1) + cost(s1, a2)
        ) / 2  # actual (sum) loss measured on the half not used for allocation
        own = 50 * ((cost(ag(h2), a1) / cost(ag(h2), a2) - 1) + (cost(ag(h1), a2) / cost(ag(h1), a1) - 1))
        print(
            f"  {name:<12} | agreement between halves {agree:5.1f}% | own-criterion difference {own:+6.1f}% | loss on the unseen half {100 * (held / u - 1):+.1f}%"
        )
    for name, ag in AGG.items():  # ③ save allocations from all data
        a = alloc(ag(S), B)
        p = f"{O}/{name.split()[0]}/b{B}"
        os.makedirs(p, exist_ok=True)
        json.dump(
            {f"f15_lg16_b{B}L_c{X}_d0": {str(l): [int(x) for x in a[l]] for l in range(L)}},
            open(f"{p}/alloc_layer_cap{X}.json", "w"),
        )
print(f"saved: {O}/<sum|norm-mean|norm-median|clip95>/b4|b8/alloc_layer_cap{X}.json")
