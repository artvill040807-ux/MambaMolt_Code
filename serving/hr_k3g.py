"""hr_k3c.py launched once per layer group and rank class (HR_K3G=1)."""

import triton
import triton.language as tl
from hr_store import _S32, _SR, _SX, load_s32, store_s32, sr16
from hr_k3c import _ZROW, _ZTOL, _ZROW_V, _ZMASK, _K3_NOGS, _K3_COEF

KMAX = 6
import os

PSPLIT, K3W = os.environ.get('HR_PSPLIT', '0') == '1', int(os.environ.get('HR_K3_WARPS', '1'))
_PS = tl.constexpr(int(PSPLIT))
assert not PSPLIT or (
    os.environ.get('MOLT_K3_NOGS') == '1'
    and os.environ.get('MOLT_K3_COEF', '0') in ('', '0')
    and os.environ.get('MOLT_ZROW_MASK', '0') in ('', '0')
    and os.environ.get('MOLT_GS2') == '4'
)


import os as _os_qg
import triton.language as _tl_qg

_QG = _tl_qg.constexpr(
    int(_os_qg.environ.get("HR_QB_GRP", "1") or 1)
)  # QB: the QG heads of one group share a row


@triton.jit
def _sel(l, a0, a1, a2, a3, a4, a5):
    return tl.where(
        l == 0, a0, tl.where(l == 1, a1, tl.where(l == 2, a2, tl.where(l == 3, a3, tl.where(l == 4, a4, a5))))
    )


_PL = ["M"] + [f"{p}{k}" for p in ("B", "C", "X", "J", "HB", "CN", "LY", "RT") for k in range(6)]


@triton.jit(do_not_specialize=_PL)
def _hr_k3g(
    CACHE,
    SS,
    IDX,
    PB,
    QB,
    Uc,
    Rm,
    Sin,
    HL,
    OFF,
    cap,
    r0,
    r0s,
    ZM,
    PA,
    M,
    B0,
    B1,
    B2,
    B3,
    B4,
    B5,
    C0,
    C1,
    C2,
    C3,
    C4,
    C5,
    X0,
    X1,
    X2,
    X3,
    X4,
    X5,
    J0,
    J1,
    J2,
    J3,
    J4,
    J5,
    HB0,
    HB1,
    HB2,
    HB3,
    HB4,
    HB5,
    CN0,
    CN1,
    CN2,
    CN3,
    CN4,
    CN5,
    LY0,
    LY1,
    LY2,
    LY3,
    LY4,
    LY5,
    RT0,
    RT1,
    RT2,
    RT3,
    RT4,
    RT5,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    KP: tl.constexpr,
):
    col = tl.program_id(0).to(tl.int64)
    l = (
        (col >= B1).to(tl.int32)
        + (col >= B2).to(tl.int32)
        + (col >= B3).to(tl.int32)
        + (col >= B4).to(tl.int32)
        + (col >= B5).to(tl.int32)
    )
    q = col - _sel(l, B0, B1, B2, B3, B4, B5)
    CN = _sel(l, CN0, CN1, CN2, CN3, CN4, CN5)
    b = q // CN
    jj = q % CN
    h = tl.load(HL + _sel(l, HB0, HB1, HB2, HB3, HB4, HB5) + jj).to(tl.int64)
    slot = tl.load(IDX + _sel(l, X0, X1, X2, X3, X4, X5) + b).to(tl.int64)
    valid = slot >= 0
    slot = tl.maximum(slot, 0)
    LYR = _sel(l, LY0, LY1, LY2, LY3, LY4, LY5)
    RT = _sel(l, RT0, RT1, RT2, RT3, RT4, RT5)
    PCOL0 = _sel(l, J0, J1, J2, J3, J4, J5) * M
    CC = CACHE + _sel(l, C0, C1, C2, C3, C4, C5)
    off = tl.load(OFF + LYR * H + h).to(tl.int64)
    n: tl.constexpr = R + 1
    UL = RT * P
    VL = RT * N
    U = CC + slot * SS + off * P
    V = CC + slot * SS + UL + off * N
    S = CC + slot * SS + UL + VL + off * _SX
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
    if _PS:
        e1, e2 = tl.arange(0, 64), tl.arange(0, 16)
        p1, p2 = tl.load(PB + pc * P + e1).to(tl.float32), tl.load(PB + pc * P + 64 + e2).to(tl.float32)
        acc1, acc2 = tl.zeros([KP, 64], tl.float32), tl.zeros([KP, 16], tl.float32)
        for k in tl.static_range(R):
            u1, u2 = tl.load(U + k * P + e1).to(tl.float32), tl.load(U + k * P + 64 + e2).to(tl.float32)
            ucol = tl.load(Uc + r0 + (k * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
            acc1 += ucol[:, None] * u1[None, :]
            acc2 += ucol[:, None] * u2[None, :]
        bp2 = tl.sqrt(tl.sum(p1 * p1, axis=0) + tl.sum(p2 * p2, axis=0))
        ib = tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
        ucol = tl.load(Uc + r0 + (R * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
        acc1 += ucol[:, None] * (p1 * ib)[None, :]
        acc2 += ucol[:, None] * (p2 * ib)[None, :]
        nu = tl.sqrt(tl.sum(acc1 * acc1, axis=1) + tl.sum(acc2 * acc2, axis=1))
        iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
        if _ZROW:
            smax = tl.max(tl.where(cm, sv, 0.0), axis=0)
            live = sv > _ZTOL * smax
            iu = tl.where(live, iu, 0.0)
        if _SR:
            tl.store(
                U + dst[:, None] * P + e1[None, :],
                sr16(
                    acc1 * iu[:, None],
                    c[:, None] * 256 + e1[None, :],
                    (LYR * H + h).to(tl.int32),
                    p1[None, :],
                ),
                mask=keep[:, None],
            )
            tl.store(
                U + dst[:, None] * P + 64 + e2[None, :],
                sr16(
                    acc2 * iu[:, None],
                    c[:, None] * 256 + 64 + e2[None, :],
                    (LYR * H + h).to(tl.int32),
                    p2[None, :],
                ),
                mask=keep[:, None],
            )
        else:
            tl.store(
                U + dst[:, None] * P + e1[None, :],
                (acc1 * iu[:, None]).to(U.dtype.element_ty),
                mask=keep[:, None],
            )
            tl.store(
                U + dst[:, None] * P + 64 + e2[None, :],
                (acc2 * iu[:, None]).to(U.dtype.element_ty),
                mask=keep[:, None],
            )
    else:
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
                sr16(
                    accu * iu[:, None], c[:, None] * 256 + pp[None, :], (LYR * H + h).to(tl.int32), p[None, :]
                ),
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


def launch_k3g(dec, buf, gs, nd, M):
    """One launch per rank class for the whole layer group"""
    t = dec.t
    pend = buf["pending"]
    assert not PSPLIT or dec.P == 80
    c0, i0 = pend[0][0], pend[0][1]
    SS, ec, ei = c0.stride(0), c0.element_size(), i0.element_size()
    for c, ix, j, o in pend:
        assert (
            c.stride(0) == SS
            and c.dtype == c0.dtype
            and ix.dtype == i0.dtype
            and ix.dim() == 1
            and ix.stride(0) == 1
        )
        assert (c.data_ptr() - c0.data_ptr()) % ec == 0 and (ix.data_ptr() - i0.data_ptr()) % ei == 0
    ge = gs + len(pend)
    for i, R in enumerate(t.classes):
        rows = [(c, ix, j, o) for c, ix, j, o in pend if t.cnt[o][i] > 0]
        if not rows:
            continue
        assert len(rows) <= KMAX, f"layers per group {len(rows)} > {KMAX}"
        pad = KMAX - len(rows)
        st = [nd * (t.pref[o][i] - t.pref[gs][i]) for c, ix, j, o in rows]
        Mi = st[-1] + nd * t.cnt[rows[-1][3]][i]
        assert st[0] == 0 and Mi == nd * (t.pref[ge][i] - t.pref[gs][i])
        B = st + [2**30] * pad
        C = [(c.data_ptr() - c0.data_ptr()) // ec for c, ix, j, o in rows] + [0] * pad
        X = [(ix.data_ptr() - i0.data_ptr()) // ei for c, ix, j, o in rows] + [0] * pad
        J = [j for c, ix, j, o in rows] + [0] * pad
        HB = [dec.hloff[o][i] for c, ix, j, o in rows] + [0] * pad
        CN = [t.cnt[o][i] for c, ix, j, o in rows] + [1] * pad
        LY = [o for c, ix, j, o in rows] + [0] * pad
        RT = [t.RT[o] for c, ix, j, o in rows] + [0] * pad
        _hr_k3g[(Mi,)](
            c0,
            SS,
            i0,
            buf["PB"],
            buf["QB"],
            buf["U"],
            buf["R"],
            buf["S"],
            dec.HL,
            t.OFF,
            dec.cap[i],
            dec.r0w[i],
            dec.r0s[i],
            dec._gsm,
            buf["PA"],
            M,
            *B,
            *C,
            *X,
            *J,
            *HB,
            *CN,
            *LY,
            *RT,
            H=dec.H,
            P=dec.P,
            PE=triton.next_power_of_2(dec.P),
            N=dec.N,
            R=R,
            KP=max(2, triton.next_power_of_2(R + 1)),
            num_warps=K3W,
        )
