"""How fast a rank-k basis goes stale during decoding (Fig. 8a).

The basis of token t0 is kept fixed and compared with the current state for MAXAGE tokens.
env: MODEL, NSEQ, ANCHORS, MAXAGE, KS, OUT
"""

import os, math, time, torch, numpy as np
import granite_common as GC

NSEQ = int(os.environ.get("NSEQ", 4))
ANCH = sorted(int(x) for x in os.environ.get("ANCHORS", "512,2048,4096").split(","))
MAXAGE = int(os.environ.get("MAXAGE", 64))
KS = [int(x) for x in os.environ.get("KS", "1,4,8").split(",")]
OUT = os.path.expanduser(os.environ.get("OUT", "results/diag_stale/stale.npz"))
KMAX = max(KS)
SPARSE = sorted(
    {a for a in (1, 2, 4, 8, 16, 32, 64) if a <= MAXAGE}
)  # ages with a fresh SVD for opt / overlap
DOMS = ("wiki", "c4")

# accumulators [dom, age(0..MAXAGE), k]
ERR = np.zeros((2, MAXAGE + 1, len(KS)))
REF = np.zeros((2, MAXAGE + 1, len(KS)))
OPT = np.zeros((2, MAXAGE + 1, len(KS)))
OREF = np.zeros((2, MAXAGE + 1, len(KS)))
OVL = np.zeros((2, MAXAGE + 1, len(KS)))
OCNT = np.zeros((2, MAXAGE + 1, len(KS)))
BASIS = {}  # (layer, anchor) -> V [b, h, N, KMAX]
NCALL = [0]


def topV(S):
    """top-KMAX right singular vectors of S [b,h,P,N] via eigh of S^T S (float64)."""
    M = S.float()
    G = M.transpose(-1, -2) @ M  # [b,h,N,N]
    w, V = torch.linalg.eigh(G)  # ascending
    return V[..., -KMAX:].flip(-1).float()  # [b,h,N,KMAX]


def out_err(S, c, V, k):
    """per-domain sums of ||S c - S V V^T c||^2 and ||S c||^2."""
    Vk = V[..., :k]
    Sc = (S @ c.unsqueeze(-1)).squeeze(-1)  # [b,h,P]
    Pc = ((S @ Vk) @ (Vk.transpose(-1, -2) @ c.unsqueeze(-1))).squeeze(-1)
    e = ((Sc - Pc) ** 2).sum((-1, -2)).double()  # [b]  (summed over heads, P)
    r = (Sc**2).sum((-1, -2)).double()
    return e, r


def dom_sum(x, b):
    x = x.cpu().numpy()
    n = b // 2
    return np.array([x[:n].sum(), x[n:].sum()])


def analyze(l, t, S, C):
    S = S.float()
    b, h = S.shape[:2]
    c = C.float().repeat_interleave(h // C.shape[1], dim=1)  # [b,h,N]
    fresh = None
    for a in ANCH:
        age = t - a
        if age < 0 or age > MAXAGE:
            continue
        if age == 0:
            BASIS[(l, a)] = topV(S)
        V = BASIS[(l, a)]
        for j, k in enumerate(KS):
            e, r = out_err(S, c, V, k)
            ERR[:, age, j] += dom_sum(e, b)
            REF[:, age, j] += dom_sum(r, b)
        if age in SPARSE:
            if fresh is None:
                fresh = topV(S)
            for j, k in enumerate(KS):
                e, r = out_err(S, c, fresh, k)
                OPT[:, age, j] += dom_sum(e, b)
                OREF[:, age, j] += dom_sum(r, b)
                ov = ((V[..., :k].transpose(-1, -2) @ fresh[..., :k]) ** 2).sum((-1, -2)) / k  # [b,h]
                OVL[:, age, j] += dom_sum(ov.mean(-1).double(), b)
                OCNT[:, age, j] += np.array([b // 2, b // 2])
                OVH.setdefault((age, k), []).append(ov.float().cpu().numpy())  # [b,h] per layer x anchor
        if age == MAXAGE:
            BASIS.pop((l, a), None)


OVH = {}
_orig = GC.Granite._ssu


def _ssu_rec(self, *a, **kw):
    out = _orig(self, *a, **kw)  # state is updated in place -> measure AFTER the update
    if getattr(self, "_rec", False):
        args = dict(zip(list(self._ssu_params), a))
        args.update(kw)
        l = NCALL[0] % self.NL
        NCALL[0] += 1
        with torch.no_grad():
            analyze(l, self._t, args["state"], args["C"])
    return out


GC.Granite._ssu = _ssu_rec


def main():
    t0 = time.time()
    G = GC.Granite()
    G.set_method("dense", 2 * NSEQ)
    T_MAX = max(ANCH) + MAXAGE + 1
    rec = {a + d for a in ANCH for d in range(MAXAGE + 1)}
    seqs = []
    for d in DOMS:
        ids = GC.load_tokens(G.tok, d, need=NSEQ * T_MAX)
        seqs.append(ids[: NSEQ * T_MAX].view(NSEQ, T_MAX))
    X = torch.cat(seqs).to(GC.dev)
    print(
        f"[STALE] model={os.environ.get('MODEL')} seqs={2*NSEQ} anchors={ANCH} maxage={MAXAGE} ks={KS} T={T_MAX}",
        flush=True,
    )
    with torch.no_grad():
        G.begin()
        lg, pkv = G.prefill(X[:, :1])
        for t in range(1, T_MAX):
            G._t = t
            G._rec = t in rec
            if t in ANCH:
                print(f"[STALE] anchor {t}  ({time.time()-t0:.0f}s)", flush=True)
            lg = G.step(X[:, t : t + 1], pkv, t)
        G.end()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(
        OUT,
        ERR=ERR,
        REF=REF,
        OPT=OPT,
        OREF=OREF,
        OVL=OVL,
        OCNT=OCNT,
        ks=np.array(KS),
        anchors=np.array(ANCH),
        maxage=MAXAGE,
        sparse=np.array(SPARSE),
        nseq=NSEQ,
        calls=NCALL[0],
    )
    np.savez(
        OUT.replace(".npz", "_heads.npz"),
        **{f"OVH_a{a_}_k{k_}": np.stack(v_) for (a_, k_), v_ in OVH.items()},
        nseq=NSEQ,
    )
    report()
    print(f"[STALE] saved {OUT}  calls={NCALL[0]}  ({time.time()-t0:.0f}s)", flush=True)


def report():
    pct = lambda e, r: 100 * math.sqrt(e / max(r, 1e-30))
    E, R = ERR.sum(0), REF.sum(0)
    print("\n[STALE] output error (%) when the basis is `age` tokens old  (wiki+c4, all anchors)")
    print(
        "  age | "
        + " | ".join(f"stale k={k:<2d}" for k in KS)
        + " | "
        + " | ".join(f"fresh k={k:<2d}" for k in KS)
        + " | "
        + " | ".join(f"ovl k={k:<2d}" for k in KS)
    )
    for age in range(MAXAGE + 1):
        if age not in (0, *SPARSE):
            continue
        s = " | ".join(f"{pct(E[age, j], R[age, j]):10.2f}" for j in range(len(KS)))
        if age in SPARSE:
            o = " | ".join(f"{pct(OPT.sum(0)[age, j], OREF.sum(0)[age, j]):10.2f}" for j in range(len(KS)))
            v = " | ".join(
                f"{100*OVL.sum(0)[age, j]/max(OCNT.sum(0)[age, j],1):8.1f}" for j in range(len(KS))
            )
        else:
            o = " | ".join(f"{pct(E[age, j], R[age, j]):10.2f}" for j in range(len(KS)))
            v = " | ".join(f"{100.0:8.1f}" for _ in KS)
        print(f"  {age:3d} | {s} | {o} | {v}")
    print("\n[STALE] refresh every D tokens -> average output error (%) over basis ages 0..D-1")
    print("    D | " + " | ".join(f"k={k:<2d}" for k in KS))
    for D in (1, 2, 4, 8, 16, 32, 64):
        if D > MAXAGE + 1:
            continue
        print(
            f"  {D:3d} | " + " | ".join(f"{pct(E[:D, j].sum(), R[:D, j].sum()):6.2f}" for j in range(len(KS)))
        )
    for di, d in enumerate(DOMS):
        print(
            f"[STALE] {d}: k=4 stale age 1/8/64 = "
            + " / ".join(
                f"{pct(ERR[di, a, KS.index(4)], REF[di, a, KS.index(4)]):.2f}"
                for a in (1, 8, MAXAGE)
                if a <= MAXAGE and 4 in KS
            )
        )


if __name__ == "__main__":
    main()
