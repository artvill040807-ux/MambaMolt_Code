"""Rotation kernel (K3) compiled for each rank class."""

import os
import triton
import triton.language as tl
from hr_store import _S32, _SR, _SX, load_s32, store_s32, sr16

_ZROW = tl.constexpr(int(os.environ.get("MOLT_ZROW", "0")))
_ZTOL = tl.constexpr(float(os.environ.get("MOLT_ZROW_TOL", "1e-7")))
_ZROW_V = tl.constexpr(int(os.environ.get("MOLT_ZROW_V", "0")))
_ZMASK = tl.constexpr(
    int(os.environ.get("MOLT_ZROW_MASK", "0"))
)  # zeroing for masked heads only; MOLT_ZROW_V=1 also clears the V row
_K3_NOGS = tl.constexpr(int(os.environ.get("MOLT_K3_NOGS", "0")))  # 1: no Gram-Schmidt in K3
_K3_COEF = tl.constexpr(
    int(os.environ.get("MOLT_K3_COEF", "0"))
)  # 1: r = p - sum(a u) with the coefficients from the readout (no inner products)
print(
    f"[MOLT-K3] hr_k3c.py: coefficients from the readout = {os.environ.get('MOLT_K3_COEF', '0')}", flush=True
)
print(
    f"[MOLT-K3] hr_k3c.py: K3 GS {'none (readout residual)' if int(os.environ.get('MOLT_K3_NOGS', '0')) else 'once'}",
    flush=True,
)
print(
    f"[MOLT-ZROW] hr_k3c.py: {'singular value < ' + str(_ZTOL) + ' x max -> empty row' if _ZROW else 'off'}",
    flush=True,
)
print(
    f"[MOLT-ZROW] hr_k3c.py: zero V = {os.environ.get('MOLT_ZROW_V', '0')}, masked heads only = {os.environ.get('MOLT_ZROW_MASK', '0')}",
    flush=True,
)


import os as _os_qg
import triton.language as _tl_qg

_QG = _tl_qg.constexpr(
    int(_os_qg.environ.get("HR_QB_GRP", "1") or 1)
)  # QB: the QG heads of one group share a row


@triton.jit
def _hr_k3c(
    CACHE,
    SS,
    IDX,
    PB,
    QB,
    Uc,
    Rm,
    Sin,
    PCOL0,
    HL,
    OFF,
    COLB,
    CN,
    HLB,
    cap,
    r0,
    r0s,
    LYR,
    RT,
    ZM,
    PA,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    KP: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    b = q // CN
    jj = q % CN
    h = tl.load(HL + HLB + jj).to(tl.int64)
    slot = tl.load(IDX + b).to(tl.int64)
    valid = slot >= 0
    slot = tl.maximum(slot, 0)
    off = tl.load(OFF + LYR * H + h).to(tl.int64)
    col = COLB + q
    n: tl.constexpr = R + 1
    UL = RT * P
    VL = RT * N
    U = CACHE + slot * SS + off * P
    V = CACHE + slot * SS + UL + off * N
    S = CACHE + slot * SS + UL + VL + off * _SX
    c = tl.arange(0, KP)
    pp = tl.arange(0, PE)
    pm = pp < P
    nn = tl.arange(0, N)
    cm = c < n
    sv = tl.load(Sin + r0s + c.to(tl.int64) * cap + col, mask=cm, other=3.0e38)
    mn = tl.min(sv, axis=0)
    m = tl.min(tl.where(sv == mn, c, 1000), axis=0)
    keep = cm & (c != m) & valid
    dst = c - (c > m).to(tl.int32)
    pc = PCOL0 + b * H + h
    p = tl.load(PB + pc * P + pp, mask=pm, other=0.0).to(tl.float32)
    rp = p
    accu = tl.zeros([KP, PE], tl.float32)
    for k in tl.static_range(R):
        Ur = tl.load(U + k * P + pp, mask=pm, other=0.0).to(tl.float32)
        if _K3_COEF:
            rp = rp - tl.load(PA + pc * 16 + k) * Ur
        elif _K3_NOGS == 0:
            ap = tl.sum(Ur * p, axis=0)
            rp = rp - ap * Ur
        ucol = tl.load(Uc + r0 + (k * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
        accu += ucol[:, None] * Ur[None, :]
    bp2 = tl.sqrt(tl.sum(rp * rp, axis=0))
    ep = rp * tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
    ucol = tl.load(Uc + r0 + (R * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
    accu += ucol[:, None] * ep[None, :]
    nu = tl.sqrt(tl.sum(accu * accu, axis=1))
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    if _ZROW:
        smax = tl.max(tl.where(cm, sv, 0.0), axis=0)
        live = sv > _ZTOL * smax
        if _ZMASK:
            live = live | (
                tl.load(ZM + LYR * H + h).to(tl.int32) == 0
            )  # heads outside the mask are never zeroed
        iu = tl.where(live, iu, 0.0)
    if _SR:
        tl.store(
            U + dst[:, None] * P + pp[None, :],
            sr16(accu * iu[:, None], c[:, None] * 256 + pp[None, :], (LYR * H + h).to(tl.int32), p[None, :]),
            mask=keep[:, None] & pm[None, :],
        )
    else:
        tl.store(
            U + dst[:, None] * P + pp[None, :],
            (accu * iu[:, None]).to(U.dtype.element_ty),
            mask=keep[:, None] & pm[None, :],
        )
    qv = tl.load(QB + (pc // _QG) * N + nn).to(tl.float32)
    rq = qv
    accv = tl.zeros([KP, N], tl.float32)
    for k in tl.static_range(R):
        Vr = tl.load(V + k * N + nn).to(tl.float32)
        aq = tl.sum(Vr * qv, axis=0)
        rq = rq - aq * Vr
        rcol = tl.load(Rm + r0 + (k * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
        accv += rcol[:, None] * Vr[None, :]
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 / tl.maximum(bq2, 1e-30), 0.0)
    rcol = tl.load(Rm + r0 + (R * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
    accv += rcol[:, None] * eq[None, :]
    nv = tl.sqrt(tl.sum(accv * accv, axis=1))
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
    if _ZROW:
        if _ZROW_V:
            iv = tl.where(live, iv, 0.0)
    if _SR:
        tl.store(
            V + dst[:, None] * N + nn[None, :],
            sr16(
                accv * iv[:, None],
                c[:, None] * 256 + nn[None, :] + 32768,
                (LYR * H + h).to(tl.int32),
                qv[None, :],
            ),
            mask=keep[:, None],
        )
    else:
        tl.store(
            V + dst[:, None] * N + nn[None, :],
            (accv * iv[:, None]).to(V.dtype.element_ty),
            mask=keep[:, None],
        )
    sst = sv * nu * nv
    if _ZROW:
        sst = tl.where(live, sst, 0.0)
    if _S32:
        store_s32(S, dst, sst, keep)
    else:
        tl.store(S + dst, sst.to(S.dtype.element_ty), mask=keep)


def build_hl(tab, dev="cuda"):
    """Heads of each rank class per layer"""
    import torch

    hl, hloff = [], []
    for r in tab.ranks:
        row = []
        for x in tab.classes:
            row.append(len(hl))
            hl += [h for h, y in enumerate(r) if y == x]
        hloff.append(row)
    return torch.tensor(hl, dtype=torch.int32, device=dev), hloff


def launch_k3c(dec, buf, cache16, idx, j, o, gs, nd, M):
    t = dec.t
    for i, R in enumerate(t.classes):
        cn = t.cnt[o][i]
        if cn == 0:
            continue
        _hr_k3c[(nd * cn,)](
            cache16,
            cache16.stride(0),
            idx,
            buf["PB"],
            buf["QB"],
            buf["U"],
            buf["R"],
            buf["S"],
            j * M,
            dec.HL,
            t.OFF,
            nd * (t.pref[o][i] - t.pref[gs][i]),
            cn,
            dec.hloff[o][i],
            dec.cap[i],
            dec.r0w[i],
            dec.r0s[i],
            o,
            t.RT[o],
            dec._gsm,
            buf["PA"],
            H=dec.H,
            P=dec.P,
            PE=triton.next_power_of_2(dec.P),
            N=dec.N,
            R=R,
            KP=max(2, triton.next_power_of_2(R + 1)),
            num_warps=1,
        )


@triton.jit
def _hr_readout_c(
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
    PCOL0,
    HL,
    OFF,
    COLB,
    CN,
    HLB,
    cap,
    r0,
    LYR,
    RT,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    R: tl.constexpr,
    KP: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    b = q // CN
    jj = q % CN
    h = tl.load(HL + HLB + jj).to(tl.int64)
    g = h // HPG
    slot = tl.load(IDX + b).to(tl.int64)
    slot = tl.maximum(slot, 0)
    off = tl.load(OFF + LYR * H + h).to(tl.int64)
    rr = tl.arange(0, KP)
    pp = tl.arange(0, PE)
    pm = pp < P
    nn = tl.arange(0, N)
    rm = rr < R
    n: tl.constexpr = R + 1
    UL = RT * P
    VL = RT * N
    base = slot * SS
    Uf = tl.load(
        CACHE + base + (off + rr[:, None]) * P + pp[None, :], mask=rm[:, None] & pm[None, :], other=0.0
    ).to(tl.float32)
    Vf = tl.load(CACHE + base + UL + (off + rr[:, None]) * N + nn[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    sg = tl.load(CACHE + base + UL + VL + off + rr, mask=rm, other=0.0).to(tl.float32)
    x = tl.load(X + b * sx + h * P + pp, mask=pm, other=0.0).to(tl.float32)
    dtr = tl.load(DT + b * sdt + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    dt = tl.where(dtr > 20.0, dtr, tl.log(1.0 + tl.exp(dtr)))
    d = tl.exp(dt * tl.load(A + h).to(tl.float32))
    p = dt * x
    qv = tl.load(Bm + b * sbc + g * N + nn).to(tl.float32)
    c = tl.load(Cm + b * sbc + g * N + nn).to(tl.float32)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(qv * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc + tl.load(DSK + h).to(tl.float32) * x
    tl.store(Y + b * sy + h * P + pp, y.to(Y.dtype.element_ty), mask=pm)
    pc = PCOL0 + b * H + h
    tl.store(PB + pc * P + pp, p, mask=pm)
    tl.store(QB + (pc // _QG) * N + nn, qv, mask=(nn < N) & ((h % _QG) == 0))
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * qv[None, :], axis=1)
    rq = qv - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(rr == R, bp, ap)
    bv = tl.where(rr == R, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(rr[:, None] == rr[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    col = COLB + q
    wmask = (rr[:, None] < n) & (rr[None, :] < n)
    tl.store(W + r0 + (rr[:, None] * n + rr[None, :]).to(tl.int64) * cap + col, Wt, mask=wmask)


def launch_readout_c(dec, x, dt, dt_bias, A, Dsk, Bm, Cm, idx, cache16, out, buf, j, o, gs, nd, M):
    t = dec.t
    for i, R in enumerate(t.classes):
        cn = t.cnt[o][i]
        if cn == 0:
            continue
        _hr_readout_c[(nd * cn,)](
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
            buf["W"],
            buf["PB"],
            buf["QB"],
            j * M,
            dec.HL,
            t.OFF,
            nd * (t.pref[o][i] - t.pref[gs][i]),
            cn,
            dec.hloff[o][i],
            dec.cap[i],
            dec.r0w[i],
            o,
            t.RT[o],
            H=dec.H,
            P=dec.P,
            PE=triton.next_power_of_2(dec.P),
            N=dec.N,
            HPG=dec.HPG,
            R=R,
            KP=max(2, triton.next_power_of_2(R + 1)),
            num_warps=1,
        )
