"""Second Gram-Schmidt pass for the readout and K3 kernels."""

import triton
import triton.language as tl
import os

ORTHO = tl.constexpr(int(os.environ.get("CGS2_ORTHO", "0")))
SFIX = tl.constexpr(int(os.environ.get("CGS2_SFIX", "0")))
_SIDE_I = int(
    os.environ.get("CGS2_SIDE", "1")
)  # second Gram-Schmidt pass: 0 none, 1 both sides, 2 value side only
SIDE = tl.constexpr(_SIDE_I)
print(
    f"[CGS2-SIDE] harness/cgs2_kernels.py: GS twice = {('none', 'both', 'U side (value) only')[_SIDE_I]}",
    flush=True,
)


_ZROW = tl.constexpr(int(os.environ.get("MOLT_ZROW", "0")))
_ZTOL = tl.constexpr(float(os.environ.get("MOLT_ZROW_TOL", "1e-7")))
print(
    f"[MOLT-ZROW] harness/cgs2_kernels.py: {'singular value < ' + str(_ZTOL) + ' x max -> empty row' if _ZROW else 'off'}",
    flush=True,
)


@triton.jit
def _readout_k1(
    U, S, V, C, PB, QB, DB, Y, W, M, col0, k: tl.constexpr, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr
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
    c = tl.load(C + pid * N + nn).to(tl.float32)
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    d = tl.load(DB + pid).to(tl.float32)

    # readout (= rankk_triton_h._readout_pqd)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc
    tl.store(Y + pid * P + pp, y)

    # K1 (= trunc_k123._k1): GS coefficients -> core W, reusing U/V in registers
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    if SIDE != 0:
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
        ap = ap + ap2
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    if SIDE == 1:
        aq2 = tl.sum(Vf * rq[None, :], axis=1)
        rq = rq - tl.sum(aq2[:, None] * Vf, axis=0)
        aq = aq + aq2
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(r[:, None] == r[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    wmask = (r[:, None] < n) & (r[None, :] < n)
    col = col0 + pid
    tl.store(W + (r[:, None] * n + r[None, :]).to(tl.int64) * M + col, Wt, mask=wmask)


@triton.jit
def _k1(U, V, PB, QB, DB, S, W, M, k: tl.constexpr, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    Uf = tl.load(U + pid * k * P + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    if SIDE != 0:
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
        ap = ap + ap2
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    Vf = tl.load(V + pid * k * N + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    if SIDE == 1:
        aq2 = tl.sum(Vf * rq[None, :], axis=1)
        rq = rq - tl.sum(aq2[:, None] * Vf, axis=0)
        aq = aq + aq2
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    decay = tl.load(DB + pid).to(tl.float32)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    dg = tl.where(rm, decay * sg, 0.0)
    Wt = tl.where(r[:, None] == r[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    wmask = (r[:, None] < n) & (r[None, :] < n)
    tl.store(W + (r[:, None] * n + r[None, :]).to(tl.int64) * M + pid, Wt, mask=wmask)


@triton.jit
def _k3(U, V, S, PB, QB, Uc, R, Sin, M, k: tl.constexpr, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    cm = c < n
    sv = tl.load(Sin + c.to(tl.int64) * M + pid, mask=cm, other=3.0e38)
    mn = tl.min(sv, axis=0)
    m = tl.min(tl.where(sv == mn, c, 1000), axis=0)
    keep = cm & (c != m)
    dst = c - (c > m).to(tl.int32)

    # U side: GS direction + Un = Uc^T [U; ep], one pass over U rows
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    rp = p
    accu = tl.zeros([KP, P], tl.float32)
    for r in tl.static_range(k):
        Ur = tl.load(U + pid * k * P + r * P + pp).to(tl.float32)
        ap = tl.sum(Ur * p, axis=0)
        rp = rp - ap * Ur
        ucol = tl.load(Uc + (r * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
        accu += ucol[:, None] * Ur[None, :]
    rp1 = rp
    if SIDE != 0:
        for r in tl.static_range(k):
            Ur = tl.load(U + pid * k * P + r * P + pp).to(tl.float32)
            rp = rp - tl.sum(Ur * rp1, axis=0) * Ur
    bp2 = tl.sqrt(tl.sum(rp * rp, axis=0))
    ep = rp * tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
    ucol = tl.load(Uc + (k * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
    accu += ucol[:, None] * ep[None, :]
    nu = tl.sqrt(tl.sum(accu * accu, axis=1))
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    if _ZROW:
        smax = tl.max(tl.where(cm, sv, 0.0), axis=0)
        live = sv > _ZTOL * smax
        iu = tl.where(live, iu, 0.0)
    xn = tl.where(keep[:, None], accu * iu[:, None], 0.0)
    if ORTHO:
        # one Newton-Schulz step: X <- (1.5 I - 0.5 X X^T) X
        gx = tl.dot(xn, tl.trans(xn), input_precision="ieee")
        eye = tl.where(c[:, None] == c[None, :], 1.0, 0.0)
        xn = tl.dot(1.5 * eye - 0.5 * gx, xn, input_precision="ieee")
        n2 = tl.sqrt(tl.sum(xn * xn, axis=1))
        xn = xn * tl.where(n2 > 0, 1.0 / tl.where(n2 > 0, n2, 1.0), 0.0)[:, None]
        nu = nu * tl.where(n2 > 0, n2, 1.0)
    tl.store(
        U + pid * k * P + dst[:, None] * P + pp[None, :],
        xn.to(U.dtype.element_ty),
        mask=keep[:, None] & (pp[None, :] < P),
    )

    # V side
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    rq = q
    accv = tl.zeros([KP, N], tl.float32)
    for r in tl.static_range(k):
        Vr = tl.load(V + pid * k * N + r * N + nn).to(tl.float32)
        aq = tl.sum(Vr * q, axis=0)
        rq = rq - aq * Vr
        rcol = tl.load(R + (r * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
        accv += rcol[:, None] * Vr[None, :]
    rq1 = rq
    if SIDE == 1:
        for r in tl.static_range(k):
            Vr = tl.load(V + pid * k * N + r * N + nn).to(tl.float32)
            rq = rq - tl.sum(Vr * rq1, axis=0) * Vr
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 / tl.maximum(bq2, 1e-30), 0.0)
    rcol = tl.load(R + (k * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
    accv += rcol[:, None] * eq[None, :]
    nv = tl.sqrt(tl.sum(accv * accv, axis=1))
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
    xn = tl.where(keep[:, None], accv * iv[:, None], 0.0)
    if ORTHO:
        # one Newton-Schulz step: X <- (1.5 I - 0.5 X X^T) X
        gx = tl.dot(xn, tl.trans(xn), input_precision="ieee")
        eye = tl.where(c[:, None] == c[None, :], 1.0, 0.0)
        xn = tl.dot(1.5 * eye - 0.5 * gx, xn, input_precision="ieee")
        n2 = tl.sqrt(tl.sum(xn * xn, axis=1))
        xn = xn * tl.where(n2 > 0, 1.0 / tl.where(n2 > 0, n2, 1.0), 0.0)[:, None]
        nv = nv * tl.where(n2 > 0, n2, 1.0)
    tl.store(
        V + pid * k * N + dst[:, None] * N + nn[None, :],
        xn.to(V.dtype.element_ty),
        mask=keep[:, None] & (nn[None, :] < N),
    )
    if SFIX:
        _sst = sv
        if _ZROW:
            _sst = tl.where(live, _sst, 0.0)
        tl.store(S + pid * k + dst, _sst.to(S.dtype.element_ty), mask=keep)
    else:
        _sst = sv * nu * nv
        if _ZROW:
            _sst = tl.where(live, _sst, 0.0)
        tl.store(S + pid * k + dst, _sst.to(S.dtype.element_ty), mask=keep)
