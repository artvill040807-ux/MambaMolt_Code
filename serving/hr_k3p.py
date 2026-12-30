"""hr_k3c.py for V stored in the P metric (V P V^T = I)."""

import triton
import triton.language as tl
from hr_store import _S32, _SR, _SX, load_s32, store_s32, sr16
from hr_k3c import _ZROW, _ZTOL, _ZROW_V, _ZMASK, _K3_NOGS, _K3_COEF


@triton.jit
def _hr_k3p(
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
    Z = tl.load(PA)  # 0.0 at run time: same instructions as hr_k3c, without its effect
    qv = tl.load(QB + pc * N + nn).to(tl.float32)
    rq = qv
    accv = tl.zeros([KP, N], tl.float32)
    for k in tl.static_range(R):
        Vr = tl.load(V + k * N + nn).to(tl.float32)
        aq = tl.sum(Vr * qv, axis=0)
        rq = rq - (Z * aq) * Vr
        rcol = tl.load(Rm + r0 + (k * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
        accv += rcol[:, None] * Vr[None, :]
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 + Z * bq2, 0.0)
    rcol = tl.load(Rm + r0 + (R * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
    accv += rcol[:, None] * eq[None, :]
    nv = tl.sqrt(tl.sum(accv * accv, axis=1))
    iv = tl.where(nv > 0, 1.0 + Z * nv, 0.0)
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
    sst = sv * nu * (1.0 + Z * nv)
    if _ZROW:
        sst = tl.where(live, sst, 0.0)
    if _S32:
        store_s32(S, dst, sst, keep)
    else:
        tl.store(S + dst, sst.to(S.dtype.element_ty), mask=keep)


def launch_k3p(dec, buf, cache16, idx, j, o, gs, nd, M):
    t = dec.t
    for i, R in enumerate(t.classes):
        cn = t.cnt[o][i]
        if cn == 0:
            continue
        _hr_k3p[(nd * cn,)](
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
