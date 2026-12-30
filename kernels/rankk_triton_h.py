"""Triton kernels of the rank-k update in the harness layout."""

import os
import torch
import triton
import triton.language as tl

_ANNOUNCED = False
READOUT_ON = os.environ.get("RANKK_TRITON_READOUT", "0") == "1"
TRUNC_WARPS = int(os.environ.get("RANKK_TRITON_TRUNC_WARPS", "1"))


@triton.jit
def _trunc_pqd(
    U,
    S,
    V,
    PB,
    QB,
    DB,
    k,
    P: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
    SWEEPS: tl.constexpr,
    NPAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k

    Uf = tl.load(U + pid * k * P + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    Vf = tl.load(V + pid * k * N + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    decay = tl.load(DB + pid).to(tl.float32)

    # Brand-GS
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    okp = bp > 1e-30
    ep = rp * tl.where(okp, 1.0 / tl.maximum(bp, 1e-30), 0.0)
    bp = tl.where(okp, bp, 0.0)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    okq = bq > 1e-30
    eq = rq * tl.where(okq, 1.0 / tl.maximum(bq, 1e-30), 0.0)
    bq = tl.where(okq, bq, 0.0)

    Ua = tl.where(r[:, None] == k, ep[None, :], Uf)
    Va = tl.where(r[:, None] == k, eq[None, :], Vf)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)

    cidx = r
    dg = tl.where(rm, decay * sg, 0.0)
    W = tl.where(r[:, None] == cidx[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    R = tl.where(r[:, None] == cidx[None, :], 1.0, 0.0)

    # parallel round-robin one-sided Jacobi (fixed sweeps)
    for _sw in range(SWEEPS):
        for rd in range(0, NPAD - 1):
            qq = (2 * rd - cidx + 2 * (NPAD - 1)) % (NPAD - 1)
            part = tl.where(qq == cidx, NPAD - 1, qq)
            part = tl.where(cidx == NPAD - 1, rd, part)
            part = tl.where(cidx >= NPAD, cidx, part)
            Pm = (r[:, None] == part[None, :]).to(tl.float32)
            Wp = tl.dot(W, Pm, input_precision="ieee")
            Rp = tl.dot(R, Pm, input_precision="ieee")
            a_s = tl.sum(W * W, axis=0)
            a_p = tl.sum(Wp * Wp, axis=0)
            ga = tl.sum(W * Wp, axis=0)
            lo = cidx < part
            al = tl.where(lo, a_s, a_p)
            be = tl.where(lo, a_p, a_s)
            rot = (part != cidx) & (tl.abs(ga) > 1e-36)
            zeta = (be - al) / (2.0 * tl.where(rot, ga, 1.0))
            sgn = tl.where(zeta >= 0, 1.0, -1.0)
            t = sgn / (tl.abs(zeta) + tl.sqrt(1.0 + zeta * zeta))
            cs = 1.0 / tl.sqrt(1.0 + t * t)
            sn = cs * t
            cs = tl.where(rot, cs, 1.0)
            sn = tl.where(rot, sn, 0.0)
            s2 = tl.where(lo, -sn, sn)
            W = cs[None, :] * W + s2[None, :] * Wp
            R = cs[None, :] * R + s2[None, :] * Rp

    # drop smallest triplet, rotate bases, renorm, compact in-place store
    Sv = tl.sqrt(tl.sum(W * W, axis=0))
    valid = cidx < n
    m = tl.argmin(tl.where(valid, Sv, 3.0e38), axis=0)
    inv = tl.where(Sv > 0, 1.0 / tl.where(Sv > 0, Sv, 1.0), 0.0)
    Uc = W * inv[None, :]
    Un = tl.dot(tl.trans(Uc), Ua, input_precision="ieee")
    Vn = tl.dot(tl.trans(R), Va, input_precision="ieee")
    nu = tl.sqrt(tl.sum(Un * Un, axis=1))
    nv = tl.sqrt(tl.sum(Vn * Vn, axis=1))
    sig = Sv * nu * nv
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
    Un = Un * iu[:, None]
    Vn = Vn * iv[:, None]
    keep = valid & (cidx != m)
    dst = cidx - (cidx > m).to(tl.int32)
    tl.store(
        U + pid * k * P + dst[:, None] * P + pp[None, :],
        Un.to(U.dtype.element_ty),
        mask=keep[:, None] & (pp[None, :] < P),
    )
    tl.store(
        V + pid * k * N + dst[:, None] * N + nn[None, :],
        Vn.to(V.dtype.element_ty),
        mask=keep[:, None] & (nn[None, :] < N),
    )
    tl.store(S + pid * k + dst, sig.to(S.dtype.element_ty), mask=keep)


@triton.jit
def _readout_pqd(U, S, V, C, PB, QB, DB, Y, k, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    rm = r < k
    Uf = tl.load(U + pid * k * P + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    Vf = tl.load(V + pid * k * N + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    c = tl.load(C + pid * N + nn).to(tl.float32)
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    d = tl.load(DB + pid).to(tl.float32)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc
    tl.store(Y + pid * P + pp, y)


def trunc_inplace(U, S, V, Pb, Qb, Db, k, sweeps):
    """U [...,k,P] S [...,k] V [...,k,N] Pb [...,P] Qb [...,N] Db [...]; leading dims flattened."""
    P, N = U.shape[-1], V.shape[-1]
    for t in (U, S, V, Pb, Qb, Db):
        assert t.is_contiguous(), "trunc_inplace: contiguous tensor required"
    M = U.numel() // (k * P)
    KP = max(16, triton.next_power_of_2(k + 1))
    NPAD = (k + 1) + ((k + 1) % 2)
    _trunc_pqd[(M,)](U, S, V, Pb, Qb, Db, k, P=P, N=N, KP=KP, SWEEPS=sweeps, NPAD=NPAD, num_warps=TRUNC_WARPS)


def readout(U, S, V, C, p, q, d):
    """U [BH,k,P] S [BH,k] V [BH,k,N] C [BH,N] p [BH,P] q [BH,N] d [BH] -> y [BH,P] fp32"""
    BH, k, P = U.shape
    N = V.shape[-1]
    U, S, V, C, p, q, d = (t.contiguous() for t in (U, S, V, C, p, q, d))
    assert (
        C.shape == (BH, N) and p.shape == (BH, P) and q.shape == (BH, N) and d.shape == (BH,)
    ), f"readout shape: C{tuple(C.shape)} p{tuple(p.shape)} q{tuple(q.shape)} d{tuple(d.shape)}"
    global _ANNOUNCED
    if not _ANNOUNCED:
        print(f"[RANKK-TRITON] fused readout ON BH={BH} k={k} U={U.dtype} C={C.dtype}", flush=True)
        _ANNOUNCED = True
    y = torch.empty(BH, P, device=U.device, dtype=torch.float32)
    _readout_pqd[(BH,)](
        U, S, V, C, p, q, d, y, k, P=P, N=N, KP=max(2, triton.next_power_of_2(k)), num_warps=4
    )
    return y


# ==================== v3: register diet ====================
# do not hold Ua/Va (= about 96 regs per lane) during the Jacobi loop.
# re-read U and V after the loop, then store the U side and the V side
TRUNC_V = int(os.environ.get("RANKK_TRITON_TRUNC_V", "2"))


@triton.jit
def _trunc_pqd_v3(
    U,
    S,
    V,
    PB,
    QB,
    DB,
    k,
    P: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
    SWEEPS: tl.constexpr,
    NPAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    uoff = pid * k * P + r[:, None] * P + pp[None, :]
    voff = pid * k * N + r[:, None] * N + nn[None, :]

    # pass 1: K coefficients only
    Uf = tl.load(U + uoff, mask=rm[:, None], other=0.0).to(tl.float32)
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    Vf = tl.load(V + voff, mask=rm[:, None], other=0.0).to(tl.float32)
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    decay = tl.load(DB + pid).to(tl.float32)

    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    cidx = r
    dg = tl.where(rm, decay * sg, 0.0)
    W = tl.where(r[:, None] == cidx[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    R = tl.where(r[:, None] == cidx[None, :], 1.0, 0.0)

    for _sw in range(SWEEPS):
        for rd in range(0, NPAD - 1):
            qq = (2 * rd - cidx + 2 * (NPAD - 1)) % (NPAD - 1)
            part = tl.where(qq == cidx, NPAD - 1, qq)
            part = tl.where(cidx == NPAD - 1, rd, part)
            part = tl.where(cidx >= NPAD, cidx, part)
            Pm = (r[:, None] == part[None, :]).to(tl.float32)
            Wp = tl.dot(W, Pm, input_precision="ieee")
            Rp = tl.dot(R, Pm, input_precision="ieee")
            a_s = tl.sum(W * W, axis=0)
            a_p = tl.sum(Wp * Wp, axis=0)
            ga = tl.sum(W * Wp, axis=0)
            lo = cidx < part
            al = tl.where(lo, a_s, a_p)
            be = tl.where(lo, a_p, a_s)
            rot = (part != cidx) & (tl.abs(ga) > 1e-36)
            zeta = (be - al) / (2.0 * tl.where(rot, ga, 1.0))
            sgn = tl.where(zeta >= 0, 1.0, -1.0)
            t = sgn / (tl.abs(zeta) + tl.sqrt(1.0 + zeta * zeta))
            cs = 1.0 / tl.sqrt(1.0 + t * t)
            sn = cs * t
            cs = tl.where(rot, cs, 1.0)
            sn = tl.where(rot, sn, 0.0)
            s2 = tl.where(lo, -sn, sn)
            W = cs[None, :] * W + s2[None, :] * Wp
            R = cs[None, :] * R + s2[None, :] * Rp

    Sv = tl.sqrt(tl.sum(W * W, axis=0))
    valid = cidx < n
    m = tl.argmin(tl.where(valid, Sv, 3.0e38), axis=0)
    inv = tl.where(Sv > 0, 1.0 / tl.where(Sv > 0, Sv, 1.0), 0.0)
    Uc = W * inv[None, :]
    keep = valid & (cidx != m)
    dst = cidx - (cidx > m).to(tl.int32)

    # U side: re-read -> recompute direction -> rotate -> store
    Uf = tl.load(U + uoff, mask=rm[:, None], other=0.0, volatile=True).to(tl.float32)
    p = tl.load(PB + pid * P + pp, volatile=True).to(tl.float32)
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp2 = tl.sqrt(tl.sum(rp * rp, axis=0))
    ep = rp * tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
    Ua = tl.where(r[:, None] == k, ep[None, :], Uf)
    Un = tl.dot(tl.trans(Uc), Ua, input_precision="ieee")
    nu = tl.sqrt(tl.sum(Un * Un, axis=1))
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    tl.store(
        U + pid * k * P + dst[:, None] * P + pp[None, :],
        (Un * iu[:, None]).to(U.dtype.element_ty),
        mask=keep[:, None] & (pp[None, :] < P),
    )

    # V side
    Vf = tl.load(V + voff, mask=rm[:, None], other=0.0, volatile=True).to(tl.float32)
    q = tl.load(QB + pid * N + nn, volatile=True).to(tl.float32)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 / tl.maximum(bq2, 1e-30), 0.0)
    Va = tl.where(r[:, None] == k, eq[None, :], Vf)
    Vn = tl.dot(tl.trans(R), Va, input_precision="ieee")
    nv = tl.sqrt(tl.sum(Vn * Vn, axis=1))
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
    tl.store(
        V + pid * k * N + dst[:, None] * N + nn[None, :],
        (Vn * iv[:, None]).to(V.dtype.element_ty),
        mask=keep[:, None] & (nn[None, :] < N),
    )
    tl.store(S + pid * k + dst, (Sv * nu * nv).to(S.dtype.element_ty), mask=keep)


def trunc_inplace(U, S, V, Pb, Qb, Db, k, sweeps):
    P, N = U.shape[-1], V.shape[-1]
    for t in (U, S, V, Pb, Qb, Db):
        assert t.is_contiguous(), "trunc_inplace: contiguous tensor required"
    M = U.numel() // (k * P)
    KP = max(16, triton.next_power_of_2(k + 1))
    NPAD = (k + 1) + ((k + 1) % 2)
    kern = _trunc_pqd_v3 if TRUNC_V == 3 else _trunc_pqd
    kern[(M,)](U, S, V, Pb, Qb, Db, k, P=P, N=N, KP=KP, SWEEPS=sweeps, NPAD=NPAD, num_warps=TRUNC_WARPS)
