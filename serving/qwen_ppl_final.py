#!/usr/bin/env python3
"""qwen_ppl.py with the final kernels (FP32 Sigma, stochastic rounding, RWT)."""

import argparse, glob, json, math, os, sys, time, importlib
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
dev = "cuda"
T4_ROW = os.environ.get("T4_ROW") or (
    "rwt" if os.environ.get("MOLT_METRIC") else "sr"
)  # row of Table 4; default: the final method
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(ROOT, "models", "Qwen3.5-9B-NVFP4fq"))
ap.add_argument("--methods", default="dense,r8,b8S,r4,b4S")
ap.add_argument("--data", default="wiki,c4")
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--max_chunks", type=int, default=0)
ap.add_argument(
    "--alloc", default=os.path.join(ROOT, "results", "calib400", "qwen35_it", "c15", "norm-median")
)
ap.add_argument("--out", default=os.path.join(ROOT, "results", "qwen_ppl"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
KVQ = os.environ.get("KVQ", "1") == "1"
os.makedirs(args.out, exist_ok=True)
from hr_vllm import load_ranks

MODE = {
    "name": "dense",
    "eng": os.environ.get("QENG", "kernel"),
    "rk": None,
    "ranks": None,
    "tab": None,
    "dec": {},
}
CUR = [None]
RO = int(os.environ.get("QREORTH", "0"))
QPOST = os.environ.get("QPOST", "0") == "1"
FIXB = os.environ.get("QFIX_BASIS", "")
FIXSAVE = os.environ.get("QFIX_SAVE", "")
ORACLE = os.environ.get("QORACLE", "0") == "1"  # keep dense, read only through P_r(S_(t-1)) every token
CH = []  # per-chunk NLL sums over 512-token windows

# diagnostic logging (only with QLOG=path; computation unchanged)
import atexit

QLOG = os.environ.get("QLOG", "")
_LG = {"calls": 0, "acc": {}}


def _lg_layer(H):
    nl = int(os.environ.get("QLOG_NL", 768 // H))
    li = _LG["calls"] % nl
    _LG["calls"] += 1
    _LG["nl"] = nl
    return li


@torch.no_grad()
def _lg_step(li, sc, rn, Uold, Unew, b, H, kmax):
    sc = sc[:, : kmax + 1].float()
    tot = sc.square().sum(-1).clamp_min(1e-30)
    ratio = sc[:, 1:] / sc[:, :-1].clamp_min(1e-30)  # [n,kmax] cut c: s_(c+1)/s_c
    tail = (
        sc.square().flip(-1).cumsum(-1).flip(-1)[:, 1:] / tot[:, None]
    )  # [n,kmax] energy fraction after cut c
    M = torch.einsum("nav,nbv->nab", Uold, Unew)
    sin2 = (rn - M.square().sum((-2, -1))).clamp_min(0)  # subspace rotation (sum of sin^2)
    z = lambda *s: torch.zeros(*s, device=sc.device)
    a = _LG["acc"].setdefault(
        li,
        {
            "ratio": z(H, kmax),
            "plat": z(H, kmax),
            "tail": z(H, kmax),
            "sin2": z(H),
            "tok": z(H),
            "rank": rn.view(b, H)[0].clone(),
        },
    )
    v = lambda x: x.view(b, H, *x.shape[1:]).sum(0)
    a["ratio"] += v(ratio)
    a["plat"] += v((ratio > 0.9).float())
    a["tail"] += v(tail)
    a["sin2"] += v(sin2)
    a["tok"] += b


def _lg_save():
    if not QLOG or not _LG["acc"]:
        return
    torch.save(
        {
            "calls": _LG["calls"],
            "nl": _LG.get("nl"),
            "acc": {k: {kk: vv.cpu() for kk, vv in d.items()} for k, d in _LG["acc"].items()},
        },
        QLOG,
    )
    print(f"[QLOG] saved {QLOG} calls={_LG['calls']} layers={len(_LG['acc'])}", flush=True)


atexit.register(_lg_save)
# PyTorch engine: re-orthogonalize every N tokens (0 = never)
FDT = (
    torch.float32 if os.environ.get("QFP32", "0") == "1" else torch.float16
)  # factor storage precision of the PyTorch engine
POS = {}


def l2n(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


# GDN: S_t = a S_(t-1) + u k^T, u = beta (v - a S_(t-1) k), o = S_t q; rows = value, columns = key
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))


# orthogonality error logging (only with QORTH=path; computation unchanged)
QORTH = os.environ.get("QORTH", "")
ORTH = {}
NANCHK = os.environ.get("QNANCHK", "0") == "1"
GS2 = int(os.environ.get("QGS2", "0"))
GSTOL = float(os.environ.get("QGSTOL", "0"))  # 1: always twice, 2: only when needed (DGKS)
ETA = float(os.environ.get("QGS_ETA", "0.70710678"))
GSC = {"p": 0, "q": 0, "n": 0}
atexit.register(
    lambda: GS2 == 2
    and GSC["n"]
    and print(
        f"[DGKS] eta {ETA} | fraction with a second projection: value side {100*GSC['p']/GSC['n']:.2f}% key side {100*GSC['q']/GSC['n']:.2f}%",
        flush=True,
    )
)


def _orth_rec(U, W, mask, b, H):
    I = torch.diag_embed(mask)
    for nm, X in (("U", U), ("W", W)):
        Xf = X.float()
        e = (Xf @ Xf.mT - I).abs().amax((-2, -1)).view(b, H).amax(0).cpu()
        key = (CUR[0], nm)
        ORTH[key] = torch.maximum(ORTH[key], e) if key in ORTH else e


def _orth_save():
    if not QORTH or not ORTH:
        return
    L = sorted({k[0] for k in ORTH})
    out = {nm: torch.stack([ORTH[(l, nm)] for l in L]).tolist() for nm in ("U", "W")}
    json.dump(out, open(QORTH, "w"))
    print(f"[QORTH] saved {QORTH} | layers {len(L)}", flush=True)


atexit.register(_orth_save)

_SVDF = [0]


def _svd_safe(X):
    """SVD with fallbacks: gesvd, then FP64 on the CPU"""
    try:
        return torch.linalg.svd(X)
    except Exception:
        _SVDF[0] += 1
        if _SVDF[0] <= 3:
            print(
                f"[SVD-FALLBACK] GPU SVD failed -> CPU FP64 (#{_SVDF[0]}, matrix {tuple(X.shape)})",
                flush=True,
            )
        U, S, Vh = torch.linalg.svd(X.double().cpu())
        return U.to(X.device, X.dtype), S.to(X.device, X.dtype), Vh.to(X.device, X.dtype)


# one-step check of the kernels against PyTorch (QSTEPCHK = steps)
STEPCHK = int(os.environ.get("QSTEPCHK", "0"))
import atexit

_QP = {}


def _qacc(nm, cs, emax=None):
    a = _QP.setdefault(nm, [0.0] * 5)
    for i, c in enumerate(cs):
        a[i] += float(c)
    if emax is not None:
        a[4] = max(a[4], emax)


def _qreport():
    for nm, a in _QP.items():
        n = max(a[0], 1)
        if nm.startswith("orth"):
            print(
                f"[QPROBE] {nm:12s} | head-steps {a[0]:.3g} | orthogonality error > 0.01 {100*a[1]/n:6.2f}% | > 0.1 {100*a[2]/n:6.3f}% | > 0.5 {100*a[3]/n:6.3f}% | max {a[4]:.3e}",
                flush=True,
            )
        else:
            print(
                f"[QPROBE] {nm:12s} | samples {a[0]:.3g} | one GS pass insufficient (<0.707) {100*a[1]/n:5.1f}% | <0.1 {100*a[2]/n:6.2f}% | <0.01 {100*a[3]/n:7.3f}%",
                flush=True,
            )


atexit.register(_qreport)
_QRHO = []
_QHS, _QL = {}, {"t": -1, "i": 0}  # per-head failure counts (layer = call order within the same t)


def _qrho_report():
    if not _QRHO:
        return
    r = torch.cat(_QRHO)
    rs = r[torch.randperm(r.numel())[:4_000_000]] if r.numel() > 4_000_000 else r
    qs = torch.quantile(rs, torch.tensor([0.5, 0.9, 0.99]))
    print(
        f"[RHO] qwen35       | samples {r.numel():.3g} | ρ p50 {qs[0]:.3f} p90 {qs[1]:.3f} p99 {qs[2]:.3f} | ρ>1.2 {100 * (r > 1.2).float().mean():5.2f}% ρ>2 {100 * (r > 2).float().mean():5.2f}%",
        flush=True,
    )
    if _QHS:
        N = torch.stack([_QHS[i][0] for i in sorted(_QHS)]).double()
        F = torch.stack([_QHS[i][1] for i in sorted(_QHS)]).double()
        fr = (F / N.clamp_min(1)).flatten()
        fs = F.flatten().sort(descending=True).values
        tot = fs.sum().clamp_min(1)
        ls = F.sum(1).sort(descending=True).values
        top = lambda v, q: 100 * v[: max(1, int(q * v.numel()))].sum() / v.sum().clamp_min(1)
        print(
            f"[RHO-HEAD] qwen35       | layers {N.shape[0]} x heads {N.shape[1]} | samples per head {N.flatten().median():.0f} | total failures {int(tot)} | heads with ≥1 failure {100 * (F > 0).double().mean():5.1f}%",
            flush=True,
        )
        print(
            f"[RHO-HEAD] qwen35       | head concentration: top 5% {top(fs, 0.05):5.1f}% / 10% {top(fs, 0.10):5.1f}% / 20% {top(fs, 0.20):5.1f}% (≈5/10/20 if uniform) | layer concentration: top 20% layers {top(ls, 0.20):5.1f}% | head failure rate p50 {100 * fr.median():.2f}% p90 {100 * fr.quantile(0.9):.2f}% max {100 * fr.max():.2f}%",
            flush=True,
        )
        out = os.environ.get("QRHO_HEAD_OUT")
        if out:
            torch.save({"n": N, "f": F}, out)


atexit.register(_qrho_report)


@torch.no_grad()
def _qprobe(prev, cur, qkv_t, ain, bin_, b, H, k, P, N, t):
    if os.environ.get("QRHO_ONLY") and t % int(os.environ.get("RHO_EVERY", "32")) != 0:
        return  # ρ only: skip steps other than sample steps
    n = b * H
    u_, w_ = H * k * P, H * k * N
    sp = lambda c: (
        c[:, :u_].float().view(n, k, P),
        c[:, u_ : u_ + w_].float().view(n, k, N),
        c[:, u_ + w_ :].float().view(n, k),
    )
    U, Vv, sg = sp(prev)
    U1, V1, S1 = sp(cur)
    kk = qkv_t[:, H * N : 2 * H * N].float().reshape(n, N)
    vv = qkv_t[:, 2 * H * N :].float().reshape(n, P)
    kk = kk * torch.rsqrt(kk.square().sum(-1, keepdim=True) + 1e-6)
    d = torch.exp(-F.softplus(ain.float().reshape(n)))
    beta = torch.sigmoid(bin_.float().reshape(n))
    Sk = torch.einsum("nkp,nk->np", U, sg * torch.einsum("nkd,nd->nk", Vv, kk))
    p = beta[:, None] * (vv - d[:, None] * Sk)
    for nm, A, x in (() if os.environ.get("QRHO_ONLY") else (("value", U, p), ("key", Vv, kk))):
        nx = x.norm(dim=-1)
        a = torch.einsum("nkp,np->nk", A, x)
        r = (x - torch.einsum("nk,nkp->np", a, A)).norm(dim=-1) / nx.clamp_min(1e-30)
        m = nx > 1e-6 * nx.max().clamp_min(1e-30)
        _qacc(nm, [m.sum(), (m & (r < 0.7071)).sum(), (m & (r < 0.1)).sum(), (m & (r < 0.01)).sum()])
    for tol in (() if os.environ.get("QRHO_ONLY") else (1e-6, 1e-3)):
        live = (S1.abs() > tol * S1.abs().amax(-1, keepdim=True).clamp_min(1e-30)).float()
        for nm, A in (("orthU", U1), ("orthV", V1)):
            e = (
                ((A @ A.mT - torch.eye(k, device=A.device)) * live[:, :, None] * live[:, None, :])
                .abs()
                .amax((-2, -1))
            )
            m = live.sum(-1) > 0
            _qacc(
                f"{nm}@{tol:g}",
                [m.sum(), (m & (e > 0.01)).sum(), (m & (e > 0.1)).sum(), (m & (e > 0.5)).sum()],
                emax=float(e[m].max()) if bool(m.any()) else 0.0,
            )
    if (
        os.environ.get("QRHO") and t % int(os.environ.get("RHO_EVERY", "32")) == 0
    ):  # ρ = kernel truncation error / (FP64 optimum ⊕ FP16 rounding)
        Sx = (
            d.float()[:, None, None] * torch.einsum("nkp,nk,nkd->npd", U.float(), sg.float(), Vv.float())
            + p.float()[:, :, None] * kk.float()[:, None, :]
        )
        _L = torch.cat(
            [d.float()[:, None, None] * sg.float()[:, :, None] * U.float(), p.float()[:, None, :]], 1
        )
        _R = torch.cat([Vv.float(), kk.float()[:, None, :]], 1)
        sv = torch.linalg.svdvals(torch.linalg.qr(_L.mT, mode="r").R @ torch.linalg.qr(_R.mT, mode="r").R.mT)
        eopt = sv[:, k:].square().sum(-1).sqrt()
        nrm = sv.square().sum(-1).sqrt()
        Se = torch.einsum("nkp,nk,nkd->npd", U1.float(), S1.float(), V1.float())
        _rr = (Sx - Se).flatten(1).norm(dim=-1) / torch.sqrt(
            eopt**2 + (2 * 2.0**-11 * nrm) ** 2
        ).clamp_min(1e-300)
        _QRHO.append(_rr[nrm > 0].float().cpu())
        _li = int(CUR[0])
        _v = (nrm > 0).view(b, H)
        _f = (_rr > 2).view(b, H) & _v
        n_, f_ = _QHS.setdefault(_li, [torch.zeros(H, dtype=torch.long), torch.zeros(H, dtype=torch.long)])
        n_ += _v.sum(0).cpu()
        f_ += _f.sum(0).cpu()


@torch.no_grad()
def _stepchk(prev, cur, qkv_t, ain, bin_, b, H, k, P, N, t):
    if os.environ.get("QPROBE"):
        return _qprobe(prev, cur, qkv_t, ain, bin_, b, H, k, P, N, t)
    gs = int(os.environ.get("MOLT_GS2", "0"))
    n = b * H
    u_, w_ = H * k * P, H * k * N
    sp = lambda c: (
        c[:, :u_].float().view(n, k, P),
        c[:, u_ : u_ + w_].float().view(n, k, N),
        c[:, u_ + w_ :].float().view(n, k),
    )
    U, Vv, sg = sp(prev)
    U1, V1, S1 = sp(cur)
    kk = qkv_t[:, H * N : 2 * H * N].float().reshape(n, N)
    vv = qkv_t[:, 2 * H * N :].float().reshape(n, P)
    kk = kk * torch.rsqrt(kk.square().sum(-1, keepdim=True) + 1e-6)
    d = torch.exp(-F.softplus(ain.float().reshape(n)))
    beta = torch.sigmoid(bin_.float().reshape(n))
    Sk = torch.einsum("nkp,nk->np", U, sg * torch.einsum("nkd,nd->nk", Vv, kk))
    p = beta[:, None] * (vv - d[:, None] * Sk)
    ap = torch.einsum("nkp,np->nk", U, p)
    rp = p - torch.einsum("nk,nkp->np", ap, U)
    if gs in (1, 2):
        a2 = torch.einsum("nkp,np->nk", U, rp)
        rp = rp - torch.einsum("nk,nkp->np", a2, U)
        ap = ap + a2
    aq = torch.einsum("nkd,nd->nk", Vv, kk)
    rq = kk - torch.einsum("nk,nkd->nd", aq, Vv)
    if gs == 1:
        b2 = torch.einsum("nkd,nd->nk", Vv, rq)
        rq = rq - torch.einsum("nk,nkd->nd", b2, Vv)
        aq = aq + b2
    bp, bq = rp.norm(dim=-1), rq.norm(dim=-1)
    ep, eq = rp / bp.clamp_min(1e-30)[:, None], rq / bq.clamp_min(1e-30)[:, None]
    C = (
        torch.diag_embed(F.pad(d[:, None] * sg, (0, 1)))
        + torch.cat([ap, bp[:, None]], 1)[:, :, None] * torch.cat([aq, bq[:, None]], 1)[:, None, :]
    )
    Uc, sc, Vch = torch.linalg.svd(C.float())
    Uc, sc, Vch = Uc.float(), sc.float(), Vch.float()
    Un = torch.einsum("nac,nap->ncp", Uc, torch.cat([U, ep[:, None]], 1))[:, :k]
    Wn = torch.einsum("nca,nad->ncd", Vch, torch.cat([Vv, eq[:, None]], 1))[:, :k]
    nu, nw = Un.norm(dim=-1), Wn.norm(dim=-1)
    Ut, Wt, St = (
        (Un / nu.clamp_min(1e-30)[..., None]).half().float(),
        (Wn / nw.clamp_min(1e-30)[..., None]).half().float(),
        (sc[:, :k] * nu * nw).half().float(),
    )
    X = lambda A, s_, B: torch.einsum("nkp,nk,nkd->npd", A, s_, B)
    Xk, Xt = X(U1, S1, V1), X(Ut, St, Wt)
    rel = (Xk - Xt).flatten(1).norm(dim=-1) / Xt.flatten(1).norm(dim=-1).clamp_min(1e-30)
    I = torch.eye(k, device=U.device)

    def ok_(A, s_):  # empty rows with ~0 singular values are excluded from the orthogonality computation
        m = (s_.abs() > 1e-6 * s_.abs().amax(-1, keepdim=True)).float()
        return ((A @ A.mT) * m[:, :, None] * m[:, None, :] - torch.diag_embed(m)).abs().amax((-2, -1))

    ek, et, e0 = (
        torch.maximum(ok_(U1, S1), ok_(V1, S1)),
        torch.maximum(ok_(Ut, St), ok_(Wt, St)),
        torch.maximum(ok_(U, sg), ok_(Vv, sg)),
    )
    w = int(rel.nan_to_num(1e30).argmax())
    if t <= 4 or t % 32 == 0 or bool((ek > 10 * et + 1e-2).any()) or float(rel.nan_to_num(1e30).max()) > 1e-2:
        print(
            f"[STEP] layer {CUR[0]} t {t} | max state difference {rel.max():.1e} (head {w}) | orthogonality before {e0.max():.1e} -> kernel {ek.max():.1e} / PyTorch {et.max():.1e} "
            f"| head {w}: kernel {ek[w]:.1e} PyTorch {et[w]:.1e} |p| {p[w].norm():.2e} |rp|/|p| {(bp[w] / p[w].norm().clamp_min(1e-30)):.1e}",
            flush=True,
        )
    if bool((ek > 10 * et + 1e-2).any()) or float(rel.nan_to_num(1e30).max()) > 0.05:
        wo = int(ek.argmax())
        Gk = U1[wo] @ U1[wo].T - I
        Gv = V1[wo] @ V1[wo].T - I
        print(
            f"[STEP-ROW] head {wo} | kernel singular values {[f'{x:.1e}' for x in S1[wo].tolist()]}",
            flush=True,
        )
        print(
            f"[STEP-ROW]   per-row orthogonality error of U {[f'{x:.1e}' for x in Gk.abs().amax(1).tolist()]}",
            flush=True,
        )
        print(
            f"[STEP-ROW]   per-row orthogonality error of V {[f'{x:.1e}' for x in Gv.abs().amax(1).tolist()]}",
            flush=True,
        )
        print(
            f"[STEP-ROW]   previous singular values {[f'{x:.1e}' for x in sg[wo].tolist()]} | PyTorch singular values {[f'{x:.1e}' for x in St[wo].tolist()]}",
            flush=True,
        )
        raise SystemExit(f"[STEP] kernel and PyTorch diverged: layer {CUR[0]} t {t}")


# PyTorch reference engine
@torch.no_grad()
def torch_core(q, k, v, g, beta, rh, scale, exact=False):
    b, T, H, Kd = k.shape
    V = v.shape[-1]
    n = b * H
    q = l2n(q.float()) * scale
    k = l2n(k.float())
    v = v.float()
    al = torch.exp(g.float())
    be = beta.float()
    out = torch.empty(b, T, H, V, device=dev)
    if exact:
        S = torch.zeros(b, H, V, Kd, device=dev)
        FIXP = None
        if MODE["name"].startswith("fix"):
            Wb = MODE["fixB"][CUR[0]][..., : MODE["fixr"]].to(dev).float()
            FIXP = Wb @ Wb.mT
        for t in range(T):
            at, bt = al[:, t, :, None, None], be[:, t, :, None]
            S = (
                at * S
                + (bt * (v[:, t] - at[..., 0] * torch.einsum("bhvk,bhk->bhv", S, k[:, t])))[..., None]
                * k[:, t, :, None, :]
            )
            if FIXP is not None:
                S = torch.einsum("bhvk,hkj->bhvj", S, FIXP)
            if MODE["name"] == "gram" and t % 4 == 3:
                MODE["gram"][CUR[0]] = MODE["gram"].get(CUR[0], 0) + torch.einsum("bhvk,bhvj->hkj", S, S)
            out[:, t] = torch.einsum("bhvk,bhk->bhv", S, q[:, t])
            if MODE["name"] == "exact16":
                S = S.half().float()  # Dense with an FP16 state (table 4)
        return out
    kmax = int(rh.max())
    mask = (torch.arange(kmax, device=dev)[None, :] < rh[:, None]).float().repeat(b, 1)
    if QLOG:
        _li = _lg_layer(H)
        rn = rh.repeat(b).float()
    if ORACLE:  # Oracle: no accumulation (the read formula is the same as online)
        rno = rh.repeat(b)
        S = torch.zeros(n, V, Kd, device=dev)
        for t in range(T):
            qf, kf, vf = q[:, t].reshape(n, Kd), k[:, t].reshape(n, Kd), v[:, t].reshape(n, V)
            a1, b1 = al[:, t].reshape(n), be[:, t].reshape(n)
            Sr = _oracle_trunc(S, rno, t)
            u = b1[:, None] * (vf - a1[:, None] * torch.einsum("nvk,nk->nv", Sr, kf))
            out[:, t] = (
                a1[:, None] * torch.einsum("nvk,nk->nv", Sr, qf) + u * (kf * qf).sum(-1, keepdim=True)
            ).view(b, H, V)
            S = (
                a1[:, None, None] * S
                + (b1[:, None] * (vf - a1[:, None] * torch.einsum("nvk,nk->nv", S, kf)))[..., None]
                * kf[:, None, :]
            )
        return out
    S0 = (be[:, 0, :, None] * v[:, 0])[..., None] * k[:, 0, :, None, :]
    out[:, 0] = torch.einsum("bhvk,bhk->bhv", S0, q[:, 0])
    Uf, sf, Vh = _svd_safe(S0.reshape(n, V, Kd))
    U = (Uf[..., :kmax].mT * mask[..., None]).to(FDT)
    s = (sf[:, :kmax] * mask).to(FDT)
    W = (Vh[:, :kmax] * mask[..., None]).to(FDT)
    for t in range(1, T):
        qf, kf, vf = q[:, t].reshape(n, Kd), k[:, t].reshape(n, Kd), v[:, t].reshape(n, V)
        a1, b1 = al[:, t].reshape(n), be[:, t].reshape(n)
        Uq, sq, Wq = U.float(), s.float(), W.float()
        Sk = torch.einsum("nrv,nr->nv", Uq, sq * torch.einsum("nrk,nk->nr", Wq, kf))
        u = b1[:, None] * (vf - a1[:, None] * Sk)
        out[:, t] = (
            a1[:, None] * torch.einsum("nrv,nr->nv", Uq, sq * torch.einsum("nrk,nk->nr", Wq, qf))
            + u * (kf * qf).sum(-1, keepdim=True)
        ).view(b, H, V)
        ap_ = torch.einsum("nrv,nv->nr", Uq, u)
        rp = u - torch.einsum("nr,nrv->nv", ap_, Uq)
        aq = torch.einsum("nrk,nk->nr", Wq, kf)
        rq = kf - torch.einsum("nr,nrk->nk", aq, Wq)
        if GS2:  # Gram-Schmidt twice (1: always, 2: only when |r| < eta|p|)
            one = torch.ones(n, device=dev, dtype=torch.bool)
            cp = one if GS2 == 1 else rp.norm(dim=-1) < ETA * u.norm(dim=-1)
            cq = one if GS2 == 1 else rq.norm(dim=-1) < ETA * kf.norm(dim=-1)
            if GS2 == 3:
                cp, cq = one, torch.zeros_like(one)  # twice on the value side only
            a2 = torch.einsum("nrv,nv->nr", Uq, rp) * cp[:, None]
            rp = rp - torch.einsum("nr,nrv->nv", a2, Uq)
            ap_ = ap_ + a2
            b2 = torch.einsum("nrk,nk->nr", Wq, rq) * cq[:, None]
            rq = rq - torch.einsum("nr,nrk->nk", b2, Wq)
            aq = aq + b2
            if GS2 == 2:
                GSC["p"] += int(cp.sum())
                GSC["q"] += int(cq.sum())
                GSC["n"] += n
        bp = rp.norm(dim=-1)
        ep = rp / bp.clamp_min(1e-30)[:, None]
        bq = rq.norm(dim=-1)
        eq = rq / bq.clamp_min(1e-30)[:, None]
        if GSTOL > 0:  # no new direction if the remaining component is at rounding level
            kp = bp > GSTOL * u.norm(dim=-1)
            kq = bq > GSTOL * kf.norm(dim=-1)
            bp = bp * kp
            ep = ep * kp[:, None]
            bq = bq * kq
            eq = eq * kq[:, None]
        A_ = torch.cat([ap_, bp[:, None]], 1)
        B_ = torch.cat([aq, bq[:, None]], 1)
        C = torch.diag_embed(F.pad(a1[:, None] * sq, (0, 1))) + A_[:, :, None] * B_[:, None, :]
        Uc, sc, Vch = torch.linalg.svd(C)
        Un = torch.einsum("nac,nav->ncv", Uc, torch.cat([Uq, ep[:, None]], 1))[:, :kmax]
        Wn = torch.einsum("nca,nak->nck", Vch, torch.cat([Wq, eq[:, None]], 1))[:, :kmax]
        nu, nw = Un.norm(dim=-1).clamp_min(1e-30), Wn.norm(dim=-1).clamp_min(1e-30)
        U = (Un / nu[..., None] * mask[..., None]).to(FDT)
        W = (Wn / nw[..., None] * mask[..., None]).to(FDT)
        s = (sc[:, :kmax] * nu * nw * mask).to(FDT)
        if QORTH and t % 64 == 0:
            _orth_rec(U, W, mask, b, H)
        if QPOST:
            out[:, t] = torch.einsum(
                "nrv,nr->nv", U.float(), s.float() * torch.einsum("nrk,nk->nr", W.float(), qf)
            ).view(b, H, V)
        if QLOG:
            _lg_step(_li, sc, rn, Uq, U.float(), b, H, kmax)
        if (
            RO and t % RO == 0
        ):  # periodic re-orthogonalization: QR(U), QR(W) -> small core SVD (state values unchanged)
            Uq, sq, Wq = U.float(), s.float(), W.float()
            Qu, Ru = torch.linalg.qr(Uq.mT)
            Qw, Rw = torch.linalg.qr(Wq.mT)
            Mc = Ru * sq[:, None, :] @ Rw.mT
            Um, sm, Vmh = torch.linalg.svd(Mc)
            U = ((Qu @ Um).mT * mask[..., None]).to(FDT)
            W = ((Qw @ Vmh.mT).mT * mask[..., None]).to(FDT)
            s = (sm * mask).to(FDT)
    return out


# exact SVD (for hr_handoff; stable even for rank-deficient inputs)
# exact SVD: after re-orthogonalization the state has rank r and topk_svd fails
def svd_exact(X, k=8, *a, **kw):
    shp, P, N = X.shape[:-2], X.shape[-2], X.shape[-1]
    U, S, Vh = torch.linalg.svd(X.float().reshape(-1, P, N), full_matrices=False)
    return (
        U[..., :k].mT.reshape(*shp, k, P).contiguous(),
        S[..., :k].reshape(*shp, k).contiguous(),
        Vh[..., :k, :].reshape(*shp, k, N).contiguous(),
    )


OR_L = int(os.environ.get("QOR_L", "32"))
_OT = {"fail": 0}


def _oracle_trunc(S, rno, t):
    if t < OR_L:
        return S  # the first 32 tokens are rank-deficient -> read the dense state as is (1.5% of all tokens)
    kmax = int(rno.max())
    try:
        from fast_handoff2 import topk_svd

        U, s, Vt = topk_svd(S.contiguous(), k=kmax, oversample=OR_L - kmax)
    except Exception:
        _OT["fail"] += 1
        Uf, sf, Vh = torch.linalg.svd(S, full_matrices=False)
        U, s, Vt = Uf[..., :kmax].mT, sf[:, :kmax], Vh[:, :kmax]
    s = s * (torch.arange(kmax, device=S.device)[None, :] < rno[:, None])
    return torch.einsum("nkv,nk,nkd->nvd", U, s, Vt)


# Triton kernel engine (same kernels as vLLM)
@torch.no_grad()
def kernel_core(q, k, v, g, beta, o, scale):
    b, T, H, Kd = k.shape
    V = v.shape[-1]
    qkv = torch.cat([q.reshape(b, T, -1), k.reshape(b, T, -1), v.reshape(b, T, -1)], -1).contiguous()
    ng = (-g.float()).clamp_min(0)
    a_in = torch.where(
        ng > 20, ng, torch.log(torch.expm1(ng.clamp_min(1e-12)))
    ).contiguous()  # softplus^-1(-g) (A_log=0, dt_bias=0)
    bb = beta.float().clamp(1e-7, 1 - 1e-7)
    b_in = (torch.log(bb) - torch.log1p(-bb)).contiguous()  # logit(beta)
    z = torch.zeros(H, device=dev)
    idx32 = torch.arange(b, device=dev, dtype=torch.int32)
    idxl = idx32.long()
    out = torch.empty(b, T, H, V, device=dev)
    buf = torch.empty(b, H * V, device=dev)
    qn, kn = l2n(q[:, 0].float()) * scale, l2n(k[:, 0].float())
    S0 = (beta[:, 0].float()[..., None] * v[:, 0].float())[..., None] * kn[
        :, :, None, :
    ]  # [b,H,V,K] exact first state
    out[:, 0] = torch.einsum("bhvk,bhk->bhv", S0, qn)
    name = MODE["name"]
    if name.startswith("r"):  # uniform rank
        kk = int(name[1:])
        from molt_gdn import GdnGroupDecoder

        if ("r", kk, b) not in MODE["dec"]:
            MODE["dec"]["r", kk, b] = GdnGroupDecoder(b, 1, G=1, overlap=False, H=H, k=kk, P=V, N=Kd, NG=H)
        dec = MODE["dec"]["r", kk, b]
        cache = torch.zeros(b, H * kk * (V + Kd + 1), device=dev, dtype=torch.float16)
        Uf, sf, Vh = _svd_safe(S0.reshape(b * H, V, Kd))
        u_, w_ = H * kk * V, H * kk * Kd
        cache[:, :u_] = Uf[..., :kk].mT.reshape(b, -1).half()
        cache[:, u_ : u_ + w_] = Vh[:, :kk].reshape(b, -1).half()
        cache[:, u_ + w_ :] = sf[:, :kk].reshape(b, -1).half()
        for t in range(1, T):
            if NANCHK or STEPCHK:
                _prev = cache.clone()
            dec.layer(0, cache, idx32, qkv[:, t], a_in[:, t], b_in[:, t], z, z, buf)
            out[:, t] = buf.view(b, H, V)
            if NANCHK and (t < 4 or t % 256 == 0 or not bool(torch.isfinite(cache).all())):
                cf = cache.float()
                fin = bool(torch.isfinite(cf).all())
                mx = cf.nan_to_num(0, 1e30, -1e30).abs().max().item()
                print(
                    f"[NAN] layer {CUR[0]} t {t} | finite {fin} | max|cache| {mx:.3e} | max|y| {buf.float().nan_to_num(0, 1e30, -1e30).abs().max().item():.3e}",
                    flush=True,
                )
                if not fin:
                    torch.save(
                        dict(
                            prev=_prev.cpu(),
                            cur=cache.cpu(),
                            t=t,
                            layer=CUR[0],
                            H=H,
                            kk=kk,
                            V=V,
                            Kd=Kd,
                            HK=MODE.get('hk', 16),
                            qkv=qkv[:, t].cpu(),
                            a_in=a_in[:, t].cpu(),
                            b_in=b_in[:, t].cpu(),
                        ),
                        os.environ.get('QNANDUMP', os.path.abspath('nan_dump.pt')),
                    )
                    raise SystemExit(f'non-finite at layer {CUR[0]} t {t} (dump saved)')
            if STEPCHK and t <= STEPCHK:
                _stepchk(_prev, cache, qkv[:, t], a_in[:, t], b_in[:, t], b, H, kk, V, Kd, t)
            if RO and t % RO == 0:
                Uc = cache[:, :u_].view(b, H, kk, V).float()
                Wc = cache[:, u_ : u_ + w_].view(b, H, kk, Kd).float()
                sc_ = cache[:, u_ + w_ :].view(b, H, kk).float()
                Qu, Ru = torch.linalg.qr(Uc.mT)
                Qw, Rw = torch.linalg.qr(Wc.mT)
                Um, sm, Vmh = torch.linalg.svd(Ru * sc_[..., None, :] @ Rw.mT)
                cache[:, :u_] = (Qu @ Um).mT.reshape(b, -1).half()
                cache[:, u_ : u_ + w_] = (Qw @ Vmh.mT).mT.reshape(b, -1).half()
                cache[:, u_ + w_ :] = sm.reshape(b, -1).half()
    else:  # HRC per-head ranks
        from hr_dec import hr_handoff, hr_dense
        from hr_store import SX, S32, SR

        if T4_ROW == 'rwt':
            import hr_gdnpf
            from hr_gdnp import HRGdnDecoder, handoff_p
        else:
            from hr_gdn import HRGdnDecoder

            handoff_p = lambda d_, f_, *a_: hr_handoff(d_.t, f_, *a_)
        try:
            from fast_handoff2 import topk_svd
        except Exception:
            from fast_handoff import topk_svd
        tab = MODE["tab"]
        if ("h", name, b) not in MODE["dec"]:
            MODE["dec"]["h", name, b] = HRGdnDecoder(tab, b, G=1, overlap=False, NG=16)
            print(
                f"[T4] row {T4_ROW} ZROW {os.environ.get('MOLT_ZROW')} GS2 {os.environ.get('MOLT_GS2')} S32 {S32} SR {SR} seed {os.environ.get('MOLT_SR_SEED')} decoder {HRGdnDecoder.__module__}",
                flush=True,
            )
            if T4_ROW == 'on':
                import read_after

                read_after.install(MODE["dec"]["h", name, b], 'gdn')
        dec = MODE["dec"]["h", name, b]
        RTMAX = max(sum(r) for r in MODE["ranks"])
        cache = torch.zeros(b, RTMAX * (V + Kd + SX), device=dev, dtype=torch.float16)
        q2, k2 = q.reshape(b, T, H, Kd), k.reshape(
            b, T, H, Kd
        )  # two value heads share one key head: pass each q, k once
        assert (
            H == 32
            and torch.equal(q2[:, :, ::2], q2[:, :, 1::2])
            and torch.equal(k2[:, :, ::2], k2[:, :, 1::2])
        )
        qkv = torch.cat(
            [q2[:, :, ::2].reshape(b, T, -1), k2[:, :, ::2].reshape(b, T, -1), v.reshape(b, T, -1)], -1
        ).contiguous()
        handoff_p(
            dec,
            (svd_exact if os.environ.get("QRO_SVD", "exact") == "exact" else topk_svd),
            S0.contiguous(),
            idxl,
            cache,
            o,
        )
        bad = torch.zeros((), device=dev, dtype=torch.long)
        for t in range(1, T):
            dec.layer(o, cache, idx32, qkv[:, t].contiguous(), a_in[:, t], b_in[:, t], z, z, buf)
            out[:, t] = buf.view(b, H, V)
            bad += (~torch.isfinite(buf).all(1)).sum()
            if RO and t % RO == 0:
                hr_handoff(
                    tab,
                    (svd_exact if os.environ.get("QRO_SVD", "exact") == "exact" else topk_svd),
                    hr_dense(tab, cache, idxl, o).float().contiguous(),
                    idxl,
                    cache,
                    o,
                )
    if not name.startswith('r'):
        print(f'[NANCOUNT] layer {o} non-finite outputs {int(bad)} of {b * (T - 1)}', flush=True)
    return out


def wrap_core(orig):
    def core(query, key, value, *a, g=None, beta=None, **kw):
        if MODE["name"] == "dense" or CUR[0] is None:
            return orig(query, key, value, *a, g=g, beta=beta, **kw)
        assert kw.get("use_qk_l2norm_in_kernel", False), "expects use_qk_l2norm_in_kernel=True"
        assert query.shape[2] == value.shape[2], f"q heads {query.shape[2]} != v heads {value.shape[2]}"
        scale = kw.get("scale") or key.shape[-1] ** -0.5
        if (
            MODE["name"] in ("exact", "gram")
            or MODE["name"].startswith("fix")
            or MODE["name"] == "exact16"
        ):
            o = torch_core(query, key, value, g, beta, None, scale, exact=True)
        elif MODE["eng"] == "torch":
            o = torch_core(query, key, value, g, beta, MODE["rk"][CUR[0]], scale)
        else:
            o = kernel_core(query, key, value, g, beta, CUR[0], scale)
        return (o.to(value.dtype), None)

    return core


def kv_fq(x, hd):
    sh = x.shape
    y = x.float().reshape(*sh[:-1], -1, hd)
    s = y.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 7.0
    return (torch.clamp(torch.round(y / s), -8, 7) * s).reshape(sh).to(x.dtype)


M = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
for nm in [x for x in dir(M) if "chunk_gated_delta_rule" in x and callable(getattr(M, x))]:
    setattr(M, nm, wrap_core(getattr(M, nm)))
if KVQ and hasattr(M, "apply_rotary_pos_emb"):
    _rope = M.apply_rotary_pos_emb

    def rope_q(q, k, *a, **kw):
        qo, ko = _rope(q, k, *a, **kw)
        return qo, kv_fq(ko, ko.shape[-1])

    M.apply_rotary_pos_emb = rope_q
from transformers import AutoTokenizer
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained(args.model)
model = M.Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
gdn = sorted(
    [m for m in model.modules() if hasattr(m, "A_log") and hasattr(m, "in_proj_qkv")],
    key=lambda m: m.layer_idx,
)
for o, m in enumerate(gdn):
    for an in [x for x in vars(m) if "chunk_gated_delta_rule" in x]:
        setattr(m, an, wrap_core(getattr(m, an)))
    m.register_forward_pre_hook(lambda mod, inp, o=o: CUR.__setitem__(0, o))
nkv = 0
if KVQ:
    for m in model.modules():
        if hasattr(m, "v_proj") and hasattr(m, "k_proj"):
            hd = getattr(m, "head_dim", None) or m.v_proj.out_features // m.config.num_key_value_heads
            m.v_proj.register_forward_hook(lambda mod, i, out, hd=hd: kv_fq(out, hd))
            nkv += 1
NL, HV, V, Kd = len(gdn), gdn[0].num_v_heads, gdn[0].head_v_dim, gdn[0].head_k_dim
print(
    f"[QPPL] GDN L{NL} HV{HV} V{V} K{Kd} | attention {nkv} layers KVQ={int(KVQ)} | engine {MODE['eng']} | batch {args.batch}",
    flush=True,
)


def _save_gram():
    if not MODE.get("gram") or not FIXSAVE:
        return
    out, fr = {}, []
    for l, G in MODE["gram"].items():
        ev, evec = torch.linalg.eigh(G.float())
        ev, evec = ev.flip(-1), evec.flip(-1)
        out[l] = evec[..., :32].float().cpu()
        fr.append((ev[..., :8].sum(-1) / ev.sum(-1)).float().cpu())
    torch.save(out, FIXSAVE)
    fr = torch.cat(fr)
    print(
        f"[FIXCAL] saved {FIXSAVE} | layers {len(out)} | basis {tuple(next(iter(out.values())).shape)} | r=8 energy mean {fr.mean():.4f} min {fr.min():.4f}",
        flush=True,
    )


def set_method(m, eng=None):
    MODE["name"] = m
    MODE["eng"] = eng or os.environ.get("QENG", "kernel")
    MODE["rk"] = MODE["ranks"] = MODE["tab"] = None
    if m in ("dense", "exact", "exact16"):
        return
    if m == "gram":
        MODE["gram"] = {}
        atexit.register(_save_gram)
        return
    if m.startswith("fix"):
        MODE["fixr"] = int(m[3:])
        MODE["fixB"] = torch.load(FIXB, map_location="cpu")
        return
    if m.startswith("r") or m.startswith("h"):
        R = [[int(m[1:])] * HV for _ in range(NL)]
        if m.startswith("h") and MODE["eng"] == "kernel":
            from hr_dec import HRTables

            MODE["tab"] = HRTables(R, H=HV, P=V, N=Kd)
    else:
        bb = int(m[1:-1])
        f = glob.glob(f"{args.alloc}/b{bb}/alloc_layer_cap*.json")[0]
        key = [x for x in json.load(open(f)) if f"b{bb}L" in x][0]
        R = load_ranks(f"{f}#{key}")
        assert len(R) == NL and len(R[0]) == HV, f"allocation {len(R)}x{len(R[0])} != {NL}x{HV}"
        print(
            f"[QPPL] HRC {m}: {f}#{key} | mean rank {np.mean(R):.2f} | min {np.min(R)} max {np.max(R)}",
            flush=True,
        )
        if MODE["eng"] == "kernel":
            from hr_dec import HRTables

            MODE["tab"] = HRTables(R, H=HV, P=V, N=Kd)
    MODE["ranks"] = R
    MODE["rk"] = torch.tensor(R, device=dev, dtype=torch.long)


def chunks_of(text, n_max):
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = ids.numel() // args.seqlen
    if n_max:
        n = min(n, n_max)
    return ids[: n * args.seqlen].view(n, args.seqlen)


def _load_pile():
    from datasets import load_dataset
    from transformers import AutoTokenizer

    try:
        ds = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
        src = "pile"
        it = iter(ds)
        next(it)
    except Exception as e:
        print("[FIXCAL] Pile failed -> C4 validation shard 1:", repr(e)[:100], flush=True)
        ds = load_dataset(
            "allenai/c4",
            data_files={"validation": "en/c4-validation.00001-of-00008.json.gz"},
            split="validation",
            streaming=True,
        )
        src = "c4-shard1"
        it = iter(ds)
    parts, tot = [], 0
    for d in it:
        if len(d["text"]) < 2000:
            continue
        parts.append(d["text"])
        tot += len(d["text"]) // 4
        if tot > 40 * args.seqlen:
            break
    ids = AutoTokenizer.from_pretrained(args.model)("\n\n".join(parts), return_tensors="pt").input_ids[0]
    n = min(ids.numel() // args.seqlen, 32)
    print(f"[FIXCAL] calibration data {src} | documents {len(parts)} | {n} x {args.seqlen}", flush=True)
    return ids[: n * args.seqlen].view(n, args.seqlen)


def load(name):
    if name == "pile":
        return _load_pile()
    if name == "wiki":
        t = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
        return chunks_of(t, args.max_chunks)
    ds = load_dataset(
        "allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation"
    )
    need, parts, tot = 77 * args.seqlen, [], 0
    for d in ds:
        parts.append(d["text"])
        tot += len(tok(d["text"]).input_ids)
        if tot >= need:
            break
    return chunks_of("\n\n".join(parts), args.max_chunks or 77)


@torch.no_grad()
def eval_ppl(X, quiet=False):
    nll, cnt, t0 = 0.0, 0, time.time()
    POS.clear()
    POS.update({j: [0.0, 0] for j in range(16)})
    CH.clear()
    for i in range(0, X.shape[0], args.batch):
        x = X[i : i + args.batch].to(dev)
        _seg = []
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        CUR[0] = None
        for s0 in range(0, h.shape[1] - 1, 512):
            lg = model.lm_head(h[:, s0 : min(s0 + 512, h.shape[1] - 1)]).float()
            _lt = F.cross_entropy(
                lg.flatten(0, 1), x[:, s0 + 1 : s0 + 1 + lg.shape[1]].flatten(), reduction="none"
            ).view(lg.shape[0], lg.shape[1])
            _l = _lt.sum().item()
            _seg.append(_lt.sum(1).cpu())
            nll += _l
            _pb = POS.setdefault(s0 // 512, [0.0, 0])
            _pb[0] += _l
            _pb[1] += lg.shape[0] * lg.shape[1]
        CH.extend(torch.stack(_seg, 1).tolist())
        cnt += x.shape[0] * (x.shape[1] - 1)
        del h
        torch.cuda.empty_cache()
        if not quiet:
            print(
                f"    batch {i // args.batch + 1}/{math.ceil(X.shape[0] / args.batch)} | ppl {math.exp(nll / cnt):.4f} | {time.time() - t0:.0f}s",
                flush=True,
            )
    return math.exp(nll / cnt)


if args.selftest:
    X = load("wiki")[:4, :512]
    R = {}
    for m, e in (
        ("dense", None),
        ("exact", "torch"),
        ("r8", "torch"),
        ("r8", "kernel"),
        ("b4S", "torch"),
        ("b4S", "kernel"),
    ):
        set_method(m, e)
        t0 = time.time()
        R[m, e] = eval_ppl(X, quiet=True)
        print(f"[QPPL-SELFTEST] {m:5s} {str(e):6s} ppl {R[m, e]:.4f} | {time.time() - t0:.0f}s", flush=True)
    d1 = abs(R["dense", None] - R["exact", "torch"]) / R["dense", None]
    d2 = abs(R["r8", "kernel"] - R["r8", "torch"]) / R["r8", "torch"]
    d3 = abs(R["b4S", "kernel"] - R["b4S", "torch"]) / R["b4S", "torch"]
    ok = d1 < 0.01 and d2 < 0.03 and d3 < 0.03 and all(math.isfinite(x) for x in R.values())
    print(
        f"[QPPL-SELFTEST] dense vs torch {100*d1:.2f}% | r8 kernel vs torch {100*d2:.2f}% | b4S kernel vs torch {100*d3:.2f}% -> "
        + ("OK" if ok else "FAIL"),
        flush=True,
    )
    sys.exit(0 if ok else 1)

for dname in args.data.split(","):
    X = load(dname)
    if os.environ.get("QCHUNKS"):
        X = X[[int(c) for c in os.environ["QCHUNKS"].split(",")]]
    print(f"\n===== {dname}: {X.shape[0]} chunks x {args.seqlen} =====", flush=True)
    for m in args.methods.split(","):
        f = f"{args.out}/{dname}_{m}.json"
        if os.path.exists(f):
            print(f"[QPPL] {dname} {m} already exists: {json.load(open(f))['ppl']:.4f}")
            continue
        set_method(m)
        t0 = time.time()
        p = eval_ppl(X)
        json.dump(
            {
                "ppl": p,
                "chunks": int(X.shape[0]),
                "seqlen": args.seqlen,
                "kvq": KVQ,
                "engine": MODE["eng"],
                "model": args.model,
                "pos": [math.exp(v[0] / v[1]) for v in POS.values() if v[1]],
                "chunk_seg_nll": CH,
                "chunk_idx": os.environ.get("QCHUNKS", ""),
            },
            open(f, "w"),
        )
        print(
            f"[QPPL-DONE] {dname} {m} ppl {p:.4f} | per position "
            + " ".join(f"{math.exp(v[0] / v[1]):.3f}" for v in POS.values() if v[1])
            + f" | {time.time() - t0:.0f}s",
            flush=True,
        )
