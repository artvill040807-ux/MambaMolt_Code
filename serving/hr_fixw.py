"""Optional re-orthogonalization for RWT (off by default, not used in the paper)."""

import json, os
import torch, triton
import triton.language as tl
from hr_store import _SR, sr16

E = os.environ.get
FK, TOL, LIST = int(E('MOLT_FIXW_K', '0')), float(E('MOLT_FIXW_TOL', '0')), E('MOLT_FIXW_LIST', '')
if FK:
    print(
        f'[MOLT-FIXW] re-orthogonalize every {FK} tokens, tol {TOL}, list {LIST or "all heads"}', flush=True
    )


@triton.jit
def _cgs2p(Z, Y, n, rr, KP: tl.constexpr):
    """Z = L Q with Q P Q^T = I. Y = Z P is carried along"""
    L = tl.zeros([KP, KP], tl.float32)
    for i in range(0, n):
        z = tl.sum(tl.where((rr == i)[:, None], Z, 0.0), axis=0)
        y = tl.sum(tl.where((rr == i)[:, None], Y, 0.0), axis=0)
        z0 = tl.sum(z * y, axis=0)
        c = tl.where(rr < i, tl.sum(Z * y[None, :], axis=1), 0.0)
        z = z - tl.sum(c[:, None] * Z, axis=0)
        y = y - tl.sum(c[:, None] * Y, axis=0)
        c2 = tl.where(rr < i, tl.sum(Z * y[None, :], axis=1), 0.0)
        z = z - tl.sum(c2[:, None] * Z, axis=0)
        y = y - tl.sum(c2[:, None] * Y, axis=0)
        n2 = tl.sum(z * y, axis=0)
        ok = (n2 > 1e-10 * z0) & (n2 > 1e-30)
        nr = tl.where(ok, tl.sqrt(tl.maximum(n2, 1e-30)), 0.0)
        iv = tl.where(ok, 1.0 / tl.maximum(nr, 1e-15), 0.0)
        Z = tl.where((rr == i)[:, None], (z * iv)[None, :], Z)
        Y = tl.where((rr == i)[:, None], (y * iv)[None, :], Y)
        L = tl.where((rr == i)[:, None], (c + c2 + tl.where(rr == i, nr, 0.0))[None, :], L)
    return Z, L


@triton.jit
def _dev(G, rm, rr):
    dg = tl.sum(tl.where(rr[:, None] == rr[None, :], G, 0.0), axis=1)
    X = G - tl.where((rr[:, None] == rr[None, :]) & (dg > 0)[:, None], 1.0, 0.0)
    X = tl.where(rm[:, None] & rm[None, :], X, 0.0)
    return tl.sum(tl.sum(X * X, axis=1), axis=0)


@triton.jit
def _cgs2(Z, n, rr, KP: tl.constexpr):
    L = tl.zeros([KP, KP], tl.float32)
    for i in range(0, n):
        z = tl.sum(tl.where((rr == i)[:, None], Z, 0.0), axis=0)
        z0 = tl.sum(z * z, axis=0)
        c = tl.where(rr < i, tl.sum(Z * z[None, :], axis=1), 0.0)
        z = z - tl.sum(c[:, None] * Z, axis=0)
        c2 = tl.where(rr < i, tl.sum(Z * z[None, :], axis=1), 0.0)
        z = z - tl.sum(c2[:, None] * Z, axis=0)
        n2 = tl.sum(z * z, axis=0)
        ok = (n2 > 1e-10 * z0) & (n2 > 1e-30)
        nr = tl.where(ok, tl.sqrt(tl.maximum(n2, 1e-30)), 0.0)
        z = z * tl.where(ok, 1.0 / tl.maximum(nr, 1e-15), 0.0)
        Z = tl.where((rr == i)[:, None], z[None, :], Z)
        L = tl.where((rr == i)[:, None], (c + c2 + tl.where(rr == i, nr, 0.0))[None, :], L)
    return Z, L


@triton.jit
def _hr_chkw(
    IDX,
    CACHE,
    SS,
    SEL,
    NS,
    RK,
    OFF,
    CTR,
    PC,
    LYR,
    RT,
    FLG,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    K: tl.constexpr,
    TOL2: tl.constexpr,
    KP: tl.constexpr,
    BK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1).to(tl.int64)
    fp = FLG + b * tl.num_programs(1) + i
    i = i * K + (tl.load(CTR) + LYR) % K
    slot = tl.load(IDX + b).to(tl.int64)
    if (slot >= 0) & (i < NS):
        h = tl.load(SEL + i).to(tl.int64)
        lh = LYR * H + h
        rr = tl.arange(0, KP)
        pp = tl.arange(0, PE)
        nn = tl.arange(0, N)
        rm = rr < tl.load(RK + lh)
        off = tl.load(OFF + lh).to(tl.int64)
        U = tl.load(
            CACHE + slot * SS + (off + rr[:, None]) * P + pp[None, :],
            mask=rm[:, None] & (pp < P)[None, :],
            other=0.0,
        ).to(tl.float32)
        bad = _dev(tl.dot(U, tl.trans(U), input_precision="ieee"), rm, rr) > TOL2
        if bad == 0:  # the P product only when U is fine
            V = tl.load(
                CACHE + slot * SS + RT * P + (off + rr[:, None]) * N + nn[None, :],
                mask=rm[:, None],
                other=0.0,
            ).to(tl.float32)
            G = tl.zeros([KP, KP], tl.float32)
            for k0 in tl.static_range(0, N, BK):
                kk = k0 + tl.arange(0, BK)
                a = tl.load(
                    CACHE + slot * SS + RT * P + (off + rr[:, None]) * N + kk[None, :],
                    mask=rm[:, None],
                    other=0.0,
                ).to(tl.float32)
                pw = tl.load(PC + ((h // HPG) * N + kk[:, None]) * (HPG * N) + (h % HPG) * N + nn[None, :])
                G += tl.dot(a, tl.dot(pw, tl.trans(V), input_precision="ieee"), input_precision="ieee")
            bad = _dev(G, rm, rr) > TOL2
        tl.store(fp, bad.to(tl.int32))
    else:
        tl.store(fp, 0)


@triton.jit
def _hr_fixw(
    IDX,
    CACHE,
    SS,
    SEL,
    NS,
    FLG,
    RK,
    OFF,
    RI,
    POS,
    CNT,
    PREF,
    CAPT,
    R0W,
    NR,
    GS,
    W,
    PB,
    QB,
    PCOL0,
    CTR,
    PC,
    LYR,
    RT,
    ND,
    CNTFIX,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    K: tl.constexpr,
    CHECK: tl.constexpr,
    COUNT: tl.constexpr,
    KP: tl.constexpr,
    BK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    slot = tl.load(IDX + b).to(tl.int64)
    i_ = tl.program_id(1).to(tl.int64)
    run = slot >= 0
    if CHECK:
        run = run & (tl.load(FLG + b * tl.num_programs(1) + i_) != 0)
    i_ = i_ * K + (tl.load(CTR) + LYR) % K
    if run & (i_ < NS):
        h = tl.load(SEL + i_).to(tl.int64)
        lh = LYR * H + h
        r = tl.load(RK + lh)
        n = r + 1
        rr = tl.arange(0, KP)
        pp = tl.arange(0, PE)
        nn = tl.arange(0, N)
        rm = rr < r
        um = rm[:, None] & (pp < P)[None, :]
        off = tl.load(OFF + lh).to(tl.int64)
        pc = PCOL0 + b * H + h
        up = CACHE + slot * SS + (off + rr[:, None]) * P + pp[None, :]
        vp = CACHE + slot * SS + RT * P + (off + rr[:, None]) * N + nn[None, :]
        qp = QB + pc * N + nn
        Uf = tl.load(up, mask=um, other=0.0).to(tl.float32)
        Vf = tl.where(
            (rr == r)[:, None], tl.load(qp)[None, :], tl.load(vp, mask=rm[:, None], other=0.0).to(tl.float32)
        )
        Yf = tl.zeros([KP, N], tl.float32)  # Z P
        for k0 in tl.static_range(0, N, BK):
            kk = k0 + tl.arange(0, BK)
            a = tl.load(
                CACHE + slot * SS + RT * P + (off + rr[:, None]) * N + kk[None, :],
                mask=rm[:, None],
                other=0.0,
            ).to(tl.float32)
            a = tl.where((rr == r)[:, None], tl.load(QB + pc * N + kk)[None, :], a)
            pw = tl.load(PC + ((h // HPG) * N + kk[:, None]) * (HPG * N) + (h % HPG) * N + nn[None, :])
            Yf += tl.dot(a, pw, input_precision="ieee")
        if r > 0:
            ri_ = tl.load(RI + lh)
            lr = LYR * NR + ri_
            col = (
                ND * (tl.load(PREF + lr) - tl.load(PREF + GS * NR + ri_))
                + b * tl.load(CNT + lr)
                + tl.load(POS + lh)
            ).to(tl.int64)
            cap = tl.load(CAPT + ri_).to(tl.int64)
            wp = W + tl.load(R0W + ri_) + (rr[:, None] * n + rr[None, :]).to(tl.int64) * cap + col
            wm = (rr[:, None] < n) & (rr[None, :] < n)
            Wt = tl.load(wp, mask=wm, other=0.0)
            sv = tl.sum(Yf, axis=0)
            Vz, Lv = _cgs2p(Vf, Yf, n, rr, KP)
            pr = PB + pc * P + pp
            e = tl.load(pr, mask=pp < P, other=0.0)
            e2 = tl.sqrt(tl.sum(e * e, axis=0))
            e = e * tl.where(e2 > 1e-30, 1.0 / tl.maximum(e2, 1e-30), 0.0)
            Uz, Lu = _cgs2(tl.where((rr == r)[:, None], e[None, :], Uf), n, rr, KP)
            Wt = tl.dot(tl.trans(Lu), tl.dot(Wt, Lv, input_precision="ieee"), input_precision="ieee")
            tl.store(qp, tl.sum(tl.where((rr == r)[:, None], Vz, 0.0), axis=0))
            tl.store(pr, tl.sum(tl.where((rr == r)[:, None], Uz, 0.0), axis=0), mask=pp < P)
            if _SR:
                tl.store(
                    vp,
                    sr16(Vz, rr[:, None] * 256 + nn[None, :] + 49152, lh.to(tl.int32), sv[None, :]),
                    mask=rm[:, None],
                )
                tl.store(
                    up,
                    sr16(Uz, rr[:, None] * 256 + pp[None, :] + 16384, lh.to(tl.int32), e[None, :]),
                    mask=um,
                )
            else:
                tl.store(vp, Vz.to(CACHE.dtype.element_ty), mask=rm[:, None])
                tl.store(up, Uz.to(CACHE.dtype.element_ty), mask=um)
            tl.store(wp, Wt, mask=wm)
            if COUNT:
                tl.atomic_add(CNTFIX + lh, 1)


class Fix:
    def __init__(s, dec):
        t = dec.t
        lst = [list(range(t.H))] * t.L if not LIST else json.load(open(LIST))
        assert len(lst) == t.L
        s.sel = [
            torch.tensor([h for h in x if t.ranks[l][h] > 0], dtype=torch.int32, device='cuda')
            for l, x in enumerate(lst)
        ]
        s.ctr = torch.zeros(1, dtype=torch.int64, device='cuda')
        s.cnt = torch.zeros(t.L * t.H, dtype=torch.int32, device='cuda')
        s.count = E('MOLT_FIX_COUNT', '0') == '1'
        s.flg = torch.zeros(dec.max_seqs * t.H, dtype=torch.int32, device='cuda')
        s.warps, s.cw = int(E('MOLT_FIX_WARPS', '4')), int(E('MOLT_FIXW_CHK_WARPS', '2'))

    def after_readout(s, dec, o, cache16, idx, buf, j, M, gs, nd):
        if o == 0:
            s.ctr.add_(1)
        sel, t = s.sel[o], dec.t
        ns = sel.numel()
        if ns == 0:
            return
        g = (nd, -(-ns // FK))
        PE = triton.next_power_of_2(dec.P)
        if TOL > 0:
            _hr_chkw[g](
                idx,
                cache16,
                cache16.stride(0),
                sel,
                ns,
                t.RK,
                t.OFF,
                s.ctr,
                dec.PC[o],
                o,
                t.RT[o],
                s.flg,
                H=dec.H,
                P=dec.P,
                PE=PE,
                N=dec.N,
                HPG=dec.HPG,
                K=FK,
                TOL2=TOL * TOL,
                KP=16,
                BK=32,
                num_warps=s.cw,
            )
        _hr_fixw[g](
            idx,
            cache16,
            cache16.stride(0),
            sel,
            ns,
            s.flg,
            t.RK,
            t.OFF,
            t.RI,
            t.POS,
            t.CNT,
            t.PREF,
            dec.CAPT,
            dec.R0W,
            t.NR,
            gs,
            buf["W"],
            buf["PB"],
            buf["QB"],
            j * M,
            s.ctr,
            dec.PC[o],
            o,
            t.RT[o],
            nd,
            s.cnt,
            H=dec.H,
            P=dec.P,
            PE=PE,
            N=dec.N,
            HPG=dec.HPG,
            K=FK,
            CHECK=TOL > 0,
            COUNT=s.count,
            KP=16,
            BK=32,
            num_warps=s.warps,
        )
