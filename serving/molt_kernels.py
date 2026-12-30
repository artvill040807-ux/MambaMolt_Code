"""Uniform-rank kernels that update vLLM's Mamba cache slots in place."""

import os
import sys

SRC = os.path.expanduser(
    os.environ.get("MOLT_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import torch
import triton
import triton.language as tl
import cupy as cp

from trunc_k123 import TruncK123, _cp_stream


@triton.jit
def _molt_readout(
    X,
    sx,
    DT,
    sdt,
    DTB,
    A,
    DSK,
    Bm,
    Cm,
    sbc,
    IDX,
    CACHE,
    SS,
    Y,
    sy,
    W,
    PB,
    QB,
    MS,
    COL0,
    H: tl.constexpr,
    k: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // H
    h = pid % H
    g = h // HPG
    slot = tl.load(IDX + b).to(tl.int64)
    valid = slot >= 0
    slot = tl.maximum(slot, 0)
    r = tl.arange(0, KP)
    pp = tl.arange(0, PE)
    pm = pp < P
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    UL = H * k * P
    VL = H * k * N
    base = slot * SS
    Uf = tl.load(
        CACHE + base + h * (k * P) + r[:, None] * P + pp[None, :], mask=rm[:, None] & pm[None, :], other=0.0
    ).to(tl.float32)
    Vf = tl.load(
        CACHE + base + UL + h * (k * N) + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0
    ).to(tl.float32)
    sg = tl.load(CACHE + base + UL + VL + h * k + r, mask=rm, other=0.0).to(tl.float32)

    x = tl.load(X + b * sx + h * P + pp, mask=pm, other=0.0).to(tl.float32)
    dtr = tl.load(DT + b * sdt + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    dt = tl.where(dtr > 20.0, dtr, tl.log(1.0 + tl.exp(dtr)))  # softplus (torch threshold 20)
    d = tl.exp(dt * tl.load(A + h).to(tl.float32))  # decay
    p = dt * x
    q = tl.load(Bm + b * sbc + g * N + nn).to(tl.float32)
    c = tl.load(Cm + b * sbc + g * N + nn).to(tl.float32)

    # readout: y = U^T diag(d*S) V c + p (q.c) + D x
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc + tl.load(DSK + h).to(tl.float32) * x
    tl.store(Y + b * sy + h * P + pp, y.to(Y.dtype.element_ty), mask=pm)
    col = COL0 + pid  # matrix column in the (group) buffers
    tl.store(PB + col * P + pp, p, mask=pm)
    tl.store(QB + col * N + nn, q)

    # K1: GS coefficients -> (k+1)x(k+1) core W (column COL0+pid, stride MS)
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(r[:, None] == r[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    wmask = (r[:, None] < n) & (r[None, :] < n)
    tl.store(W + (r[:, None] * n + r[None, :]).to(tl.int64) * MS + col, Wt, mask=wmask)


@triton.jit
def _molt_k3(
    CACHE,
    SS,
    IDX,
    PB,
    QB,
    Uc,
    R,
    Sin,
    M,
    H: tl.constexpr,
    k: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // H
    h = pid % H
    slot = tl.load(IDX + b).to(tl.int64)
    valid = slot >= 0
    slot = tl.maximum(slot, 0)
    UL = H * k * P
    VL = H * k * N
    U = CACHE + slot * SS + h * (k * P)
    V = CACHE + slot * SS + UL + h * (k * N)
    S = CACHE + slot * SS + UL + VL + h * k
    c = tl.arange(0, KP)
    pp = tl.arange(0, PE)
    pm = pp < P
    nn = tl.arange(0, N)
    n = k + 1
    cm = c < n
    sv = tl.load(Sin + c.to(tl.int64) * M + pid, mask=cm, other=3.0e38)
    mn = tl.min(sv, axis=0)
    m = tl.min(tl.where(sv == mn, c, 1000), axis=0)
    keep = cm & (c != m) & valid
    dst = c - (c > m).to(tl.int32)

    p = tl.load(PB + pid * P + pp, mask=pm, other=0.0).to(tl.float32)
    rp = p
    accu = tl.zeros([KP, PE], tl.float32)
    for r in tl.static_range(k):
        Ur = tl.load(U + r * P + pp, mask=pm, other=0.0).to(tl.float32)
        ap = tl.sum(Ur * p, axis=0)
        rp = rp - ap * Ur
        ucol = tl.load(Uc + (r * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
        accu += ucol[:, None] * Ur[None, :]
    bp2 = tl.sqrt(tl.sum(rp * rp, axis=0))
    ep = rp * tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
    ucol = tl.load(Uc + (k * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
    accu += ucol[:, None] * ep[None, :]
    nu = tl.sqrt(tl.sum(accu * accu, axis=1))
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    tl.store(
        U + dst[:, None] * P + pp[None, :],
        (accu * iu[:, None]).to(U.dtype.element_ty),
        mask=keep[:, None] & (pp[None, :] < P),
    )  # U loads are done; V side never reads U

    q = tl.load(QB + pid * N + nn).to(tl.float32)
    rq = q
    accv = tl.zeros([KP, N], tl.float32)
    for r in tl.static_range(k):
        Vr = tl.load(V + r * N + nn).to(tl.float32)
        aq = tl.sum(Vr * q, axis=0)
        rq = rq - aq * Vr
        rcol = tl.load(R + (r * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
        accv += rcol[:, None] * Vr[None, :]
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 / tl.maximum(bq2, 1e-30), 0.0)
    rcol = tl.load(R + (k * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
    accv += rcol[:, None] * eq[None, :]
    nv = tl.sqrt(tl.sum(accv * accv, axis=1))
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)

    tl.store(
        V + dst[:, None] * N + nn[None, :],
        (accv * iv[:, None]).to(V.dtype.element_ty),
        mask=keep[:, None] & (nn[None, :] < N),
    )
    tl.store(S + dst, (sv * nu * nv).to(S.dtype.element_ty), mask=keep)


class MoltDecoder:
    """Decoder for the whole model"""

    def __init__(self, max_seqs, H=128, k=8, P=64, N=128, G=8, w_read=1, w_k3=1):
        assert k == 8, "K2 is 9x9 Jacobi -> rank 8 only"
        self.H, self.k, self.P, self.N, self.HPG = H, k, P, N, H // G
        self.Mmax = max_seqs * H
        self.T = TruncK123(self.Mmax, k=k, P=P, N=N, w1=1, w3=1, verbose=True)  # W/Uc/R/Sv + compiled K2
        self.PB = torch.empty(self.Mmax, P, device="cuda", dtype=torch.float32)
        self.QB = torch.empty(self.Mmax, N, device="cuda", dtype=torch.float32)
        self.w_read, self.w_k3 = w_read, w_k3

    def __call__(self, cache16, idx, x, dt, dt_bias, A, Dsk, Bm, Cm, out):
        """cache16 [slots, H*k*(P+N+1)], idx [nd], x [nd, H*P], dt [nd, H], Bm, Cm [nd, G*N], out [nd, H*P]"""
        H, k, P, N = self.H, self.k, self.P, self.N
        nd = x.shape[0]
        M = nd * H
        assert M <= self.Mmax, f"decode rows {nd} > MOLT_MAX_SEQS"
        assert Bm.stride(0) == Cm.stride(0) and x.stride(-1) == 1 and Bm.stride(-1) == 1
        T = self.T
        _molt_readout[(M,)](
            x,
            x.stride(0),
            dt,
            dt.stride(0),
            dt_bias,
            A,
            Dsk,
            Bm,
            Cm,
            Bm.stride(0),
            idx,
            cache16,
            cache16.stride(0),
            out,
            out.stride(0),
            T.W,
            self.PB,
            self.QB,
            M,
            0,
            H=H,
            k=k,
            P=P,
            PE=triton.next_power_of_2(P),
            N=N,
            HPG=self.HPG,
            KP=16,
            num_warps=self.w_read,
        )
        with _cp_stream():
            T.fn(((M + 63) // 64,), (64,), (T._cw, T._cu, T._cr, T._cs, cp.int32(M)))
        _molt_k3[(M,)](
            cache16,
            cache16.stride(0),
            idx,
            self.PB,
            self.QB,
            T.Uc,
            T.R,
            T.Sv,
            M,
            H=H,
            k=k,
            P=P,
            PE=triton.next_power_of_2(P),
            N=N,
            KP=16,
            num_warps=self.w_k3,
        )
