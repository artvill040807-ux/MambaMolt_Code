"""RWT for Mamba-2. S = U Sg V with V P V^T = I, one extra product P B per token."""

import os
import torch
import triton
import triton.language as tl
import hr_dec
from hr_dec import HRGroupDecoder
import hr_fixw  # optional re-orthogonalization (off by default)
from hr_store import _S32, load_s32, _SR, sr16
from hr_gdnp import (
    load_metric,
    handoff_p,
    launch_k3p,
    launch_k3gp,
)  # noqa: F401  (also checks MOLT_GS2=4, MOLT_K3_NOGS=1, HR_QB_GRP=1, no K23)


@triton.jit
def _pb_kernel(
    BM_,
    sb,
    PC,
    OUT,
    B,
    N: tl.constexpr,
    HPG: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    rm = tl.program_id(1).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    ok = rm[:, None] < B
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in tl.static_range(0, N, BK):
        kk = k0 + tl.arange(0, BK)
        a = tl.load(BM_ + rm[:, None] * sb + g * N + kk[None, :], mask=ok, other=0.0).to(tl.float32)
        w = tl.load(PC + (g * N + kk[:, None]) * (HPG * N) + cols[None, :])
        acc += tl.dot(a, w, input_precision="ieee")
    tl.store(OUT + (g * B + rm[:, None]) * (HPG * N) + cols[None, :], acc, mask=ok)


@triton.jit
def _hr_mambap_readout(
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
    RK,
    OFF,
    RI,
    POS,
    CNT,
    PREF,
    CAPT,
    R0W,
    NR,
    LYR,
    GS,
    RT,
    ND,
    PKB,
    LAM,
    H: tl.constexpr,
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
    slot = tl.maximum(slot, 0)
    lh = LYR * H + h
    r = tl.load(RK + lh)
    off = tl.load(OFF + lh).to(tl.int64)
    ri = tl.load(RI + lh)
    rr = tl.arange(0, KP)
    pp = tl.arange(0, PE)
    pm = pp < P
    nn = tl.arange(0, N)
    rm = rr < r
    n = r + 1
    UL = RT * P
    VL = RT * N
    base = slot * SS
    Uf = tl.load(
        CACHE + base + (off + rr[:, None]) * P + pp[None, :], mask=rm[:, None] & pm[None, :], other=0.0
    ).to(tl.float32)
    Vf = tl.load(CACHE + base + UL + (off + rr[:, None]) * N + nn[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    if _S32:
        sg = load_s32(CACHE + base + UL + VL, off + rr, rm)
    else:
        sg = tl.load(CACHE + base + UL + VL + off + rr, mask=rm, other=0.0).to(tl.float32)
    x = tl.load(X + b * sx + h * P + pp, mask=pm, other=0.0).to(tl.float32)
    dtr = tl.load(DT + b * sdt + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    dt = tl.where(dtr > 20.0, dtr, tl.log(1.0 + tl.exp(dtr)))
    d = tl.exp(dt * tl.load(A + h).to(tl.float32))
    p = dt * x
    q = tl.load(Bm + b * sbc + g * N + nn).to(tl.float32)
    c = tl.load(Cm + b * sbc + g * N + nn).to(tl.float32)
    pk = tl.load(PKB + ((g * ND + b) * HPG + h % HPG) * N + nn)  # P B
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc + tl.load(DSK + h).to(tl.float32) * x
    tl.store(Y + b * sy + h * P + pp, y.to(Y.dtype.element_ty), mask=pm)
    pc = PCOL0 + pid
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)  # value side: DGKS as before
    ap2 = tl.sum(Uf * rp[None, :], axis=1)
    rp = tl.where(dgk, rp - tl.sum(ap2[:, None] * Uf, axis=0), rp)
    ap = tl.where(dgk, ap + ap2, ap)
    tl.store(PB + pc * P + pp, rp, mask=pm)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * pk[None, :], axis=1)  # key side in the P metric
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    hh = tl.sum(rq * rq, axis=0)
    b2 = tl.sum(
        rq * pk, axis=0
    )  # |r|^2 in the P metric. r is small when keys repeat, then this is mostly rounding:
    b2 = tl.minimum(
        tl.maximum(b2, tl.load(LAM + lh * 2) * hh), tl.load(LAM + lh * 2 + 1) * hh
    )  # keep it between lambda_min |r|^2 and lambda_max |r|^2
    ok = hh > 1.52587890625e-05 * tl.sum(
        aq * aq * tl.sum(Vf * Vf, axis=1), axis=0
    )  # (8 x 2^-11)^2: below that r is only the FP16 rounding of V
    ok = ok & (b2 > 1e-30)
    bq = tl.where(ok, tl.sqrt(tl.maximum(b2, 1e-30)), 0.0)
    tl.store(QB + pc * N + nn, rq * tl.where(ok, 1.0 / tl.maximum(bq, 1e-15), 0.0))

    av = tl.where(rr == r, bp, ap)
    bv = tl.where(rr == r, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(rr[:, None] == rr[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    lr = LYR * NR + ri
    col = (
        ND * (tl.load(PREF + lr) - tl.load(PREF + GS * NR + ri)) + b * tl.load(CNT + lr) + tl.load(POS + lh)
    ).to(tl.int64)
    cap = tl.load(CAPT + ri).to(tl.int64)
    r0 = tl.load(R0W + ri)
    wmask = (rr[:, None] < n) & (rr[None, :] < n)
    tl.store(W + r0 + (rr[:, None] * n + rr[None, :]).to(tl.int64) * cap + col, Wt, mask=wmask)


@triton.jit
def _hr_mambap_refresh(
    IDX,
    CACHE,
    SS,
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
    QB,
    PCOL0,
    CTR,
    PC,
    LYR,
    RT,
    ND,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BK: tl.constexpr,
):
    """Restores V P V^T = I with a Cholesky factor; the layers take turns"""
    b = tl.program_id(0).to(tl.int64)
    slot = tl.load(IDX + b).to(tl.int64)
    if (slot >= 0) & ((tl.load(CTR) + LYR) % K == 0):
        h = tl.program_id(1).to(tl.int64)
        lh = LYR * H + h
        r = tl.load(RK + lh)
        n = r + 1
        rr = tl.arange(0, KP)
        nn = tl.arange(0, N)
        rm = rr < r
        ptr = CACHE + slot * SS + RT * P + (tl.load(OFF + lh).to(tl.int64) + rr[:, None]) * N + nn[None, :]
        qp = QB + (PCOL0 + b * H + h) * N + nn
        Vf = tl.where(
            (rr == r)[:, None], tl.load(qp)[None, :], tl.load(ptr, mask=rm[:, None], other=0.0).to(tl.float32)
        )
        Wf = tl.zeros([KP, N], tl.float32)  # Z P
        for k0 in tl.static_range(0, N, BK):
            kk = k0 + tl.arange(0, BK)
            a = tl.load(
                CACHE + slot * SS + RT * P + (tl.load(OFF + lh).to(tl.int64) + rr[:, None]) * N + kk[None, :],
                mask=rm[:, None],
                other=0.0,
            ).to(tl.float32)
            a = tl.where((rr == r)[:, None], tl.load(QB + (PCOL0 + b * H + h) * N + kk)[None, :], a)
            pw = tl.load(PC + ((h // HPG) * N + kk[:, None]) * (HPG * N) + (h % HPG) * N + nn[None, :])
            Wf += tl.dot(a, pw, input_precision="ieee")
        sig = tl.sum(Wf, axis=0)
        G = tl.dot(Vf, tl.trans(Wf), input_precision="ieee")  # Z P Z^T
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
        T = tl.where(rr[:, None] == rr[None, :], 1.0, 0.0)
        Lm = tl.zeros([KP, KP], tl.float32)
        for i in range(0, n):  # Cholesky G = L L^T, T = L^-1
            c = tl.sum(tl.where((rr == i)[None, :], G, 0.0), axis=1)
            n2 = tl.sum(tl.where(rr == i, c, 0.0), axis=0)
            iv = tl.where(n2 > 1e-5, tl.rsqrt(tl.maximum(n2, 1e-5)), 0.0)  # empty (or dependent) row: stays 0
            c = tl.where((rr >= i) & (rr < n), c * iv, 0.0)  # column i of L
            ti = tl.sum(tl.where((rr == i)[:, None], T, 0.0), axis=0) * iv
            e = tl.where(rr > i, c, 0.0)[:, None]
            T = tl.where((rr == i)[:, None], ti[None, :], T - e * ti[None, :])
            G = G - e * c[None, :]
            Lm = tl.where((rr == i)[None, :], c[:, None], Lm)
        Wt = tl.dot(Wt, Lm, input_precision="ieee")
        Vf = tl.dot(T, Vf, input_precision="ieee")
        tl.store(wp, Wt, mask=wm)
        tl.store(qp, tl.sum(tl.where((rr == r)[:, None], Vf, 0.0), axis=0))
        if _SR:
            tl.store(
                ptr,
                sr16(Vf, rr[:, None] * 256 + nn[None, :] + 65536, lh.to(tl.int32), sig[None, :]),
                mask=rm[:, None],
            )
        else:
            tl.store(ptr, Vf.to(CACHE.dtype.element_ty), mask=rm[:, None])


class HRMambaPDecoder(HRGroupDecoder):
    W_READ = int(os.environ.get("MOLT_MAMBA_WARPS", "1"))

    def __init__(self, tab, max_seqs, G=6, overlap=False, NG=8, metric=None, **kw):
        assert tab.N & (tab.N - 1) == 0
        super().__init__(tab, max_seqs, G=G, overlap=overlap, NG=NG, **kw)
        assert not self.defer and not self.skip_last
        assert all(
            float(x["PA"].abs().max()) == 0.0 for x in self.bufs
        ), "PA must stay zero (hr_k3p uses PA[0] as 0)"
        self.NGR = NG
        self.REF = int(os.environ.get("MOLT_HG_REF", "0"))  # 0: off. K: every layer once in K tokens
        self.ctr = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.F, self.Fi, self.PC, self.LAM = metric or load_metric(
            os.path.expanduser(os.environ["MOLT_METRIC"]), tab.L, tab.H, tab.N, tab.H // NG, "cuda"
        )

    def pb(self, o, Bm):
        nd, C = Bm.shape[0], self.HPG * self.N
        out = torch.empty(self.NGR, nd, C, device=Bm.device, dtype=torch.float32)
        _pb_kernel[(self.NGR, triton.cdiv(nd, 32), C // 64)](
            Bm, Bm.stride(0), self.PC[o], out, nd, N=self.N, HPG=self.HPG, BM=32, BN=64, BK=32, num_warps=4
        )
        return out

    def _truncate(self, buf, nd, M, gs, ge):
        old = hr_dec.launch_k3c, hr_dec.launch_k3g
        hr_dec.launch_k3c, hr_dec.launch_k3g = launch_k3p, launch_k3gp
        try:
            super()._truncate(buf, nd, M, gs, ge)
        finally:
            hr_dec.launch_k3c, hr_dec.launch_k3g = old

    def layer(self, o, cache16, idx, x, dt, dt_bias, A, Dsk, Bm, Cm, out):
        t, H, P, N = self.t, self.H, self.P, self.N
        nd = x.shape[0]
        M = nd * H
        assert (
            nd <= self.max_seqs and Bm.stride(-1) == 1 and Cm.stride(-1) == 1 and Bm.stride(0) == Cm.stride(0)
        )
        Ge = self.g_eff(M)
        g, j = divmod(o, Ge)
        gs = g * Ge
        Gg = min(Ge, self.n_layers - gs)
        buf = self.bufs[g % 2]
        if j == 0:
            buf["pending"] = []
            if self.overlap and g >= 2:
                torch.cuda.current_stream().wait_event(self.ev[g % 2])
        _hr_mambap_readout[(M,)](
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
            t.RK,
            t.OFF,
            t.RI,
            t.POS,
            t.CNT,
            t.PREF,
            self.CAPT,
            self.R0W,
            t.NR,
            o,
            gs,
            t.RT[o],
            nd,
            PKB=self.pb(o, Bm),
            LAM=self.LAM,
            H=H,
            P=P,
            PE=triton.next_power_of_2(P),
            N=N,
            HPG=self.HPG,
            KP=16,
            num_warps=self.W_READ,
        )
        if self.REF:
            if o == 0:
                self.ctr.add_(1)
            _hr_mambap_refresh[(nd, H)](
                idx,
                cache16,
                cache16.stride(0),
                t.RK,
                t.OFF,
                t.RI,
                t.POS,
                t.CNT,
                t.PREF,
                self.CAPT,
                self.R0W,
                t.NR,
                gs,
                buf["W"],
                buf["QB"],
                j * M,
                self.ctr,
                self.PC[o],
                o,
                t.RT[o],
                nd,
                H=H,
                P=P,
                N=N,
                HPG=self.HPG,
                K=self.REF,
                KP=16,
                BK=32,
                num_warps=int(os.environ.get("HR_REF_WARPS", "4")),
            )
        if hr_fixw.FK:
            if self.fix is None:
                self.fix = hr_fixw.Fix(self)
            self.fix.after_readout(self, o, cache16, idx, buf, j, M, gs, nd)
        buf["pending"].append((cache16, idx, j, o))
        if j == Gg - 1:
            if self.overlap:
                self.side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.side):
                    self._truncate(buf, nd, M, gs, gs + Gg)
                    self.ev[g % 2].record(self.side)
            else:
                self._truncate(buf, nd, M, gs, gs + Gg)
        if self.overlap and o == self.n_layers - 1:
            torch.cuda.current_stream().wait_stream(self.side)
