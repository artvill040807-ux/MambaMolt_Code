"""Per-head ranks for Gated DeltaNet: readout and core matrix. K2 and K3 come from hr_dec.py."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import torch
import triton
import triton.language as tl
from hr_store import _S32, _SR, _SX, load_s32, store_s32, sr16
from hr_dec import HRGroupDecoder

_GS2 = tl.constexpr(int(os.environ.get("MOLT_GS2", "0")))
_NOGS = tl.constexpr(int(os.environ.get("MOLT_K3_NOGS", "0")))
_qg_env = int(os.environ.get("HR_QB_GRP", "1") or 1)
_QG = tl.constexpr(_qg_env)  # QB: the _QG value heads of one key head share a row (2 for Qwen3.5-9B)
assert (
    _qg_env == 1 or int(os.environ.get("MOLT_GS2", "0")) != 1
), "HR_QB_GRP>1 cannot be used with MOLT_GS2=1 (per-head rq)"
assert not int(os.environ.get("MOLT_K3_NOGS", "0")) or int(os.environ.get("MOLT_GS2", "0")) in (
    2,
    4,
    5,
), "MOLT_K3_NOGS=1 needs MOLT_GS2=2/4/5"  # keeps new directions orthogonal
print(
    f"[MOLT-GS2] hr_gdn.py: Gram-Schmidt {'twice (value and key)' if _GS2 == 1 else 'twice (value side)' if _GS2 == 2 else 'twice (value side, masked heads)' if _GS2 == 3 else 'second pass when needed (DGKS, value side)' if _GS2 == 4 else 'second pass when needed (DGKS, branch)' if _GS2 == 5 else 'second pass when needed (mode 6)' if _GS2 == 6 else 'once'}",
    flush=True,
)


@triton.jit
def _hr_gdn_readout(
    QKV,
    sq,
    AIN,
    BIN,
    sab,
    ALOG,
    DTB,
    IDX,
    CACHE,
    SS,
    Y,
    sy,
    W,
    PB,
    QB,
    PCOL0,
    scale,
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
    GSM,
    H: tl.constexpr,
    HK: tl.constexpr,
    P: tl.constexpr,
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
    gsf = 0
    if _GS2 == 3:
        gsf = tl.load(GSM + lh).to(tl.int32)  # second pass for this (layer, head)
    r = tl.load(RK + lh)
    off = tl.load(OFF + lh).to(tl.int64)
    ri = tl.load(RI + lh)
    rr = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    rm = rr < r
    n = r + 1
    UL = RT * P
    VL = RT * N
    base = slot * SS
    Uf = tl.load(CACHE + base + (off + rr[:, None]) * P + pp[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    Vf = tl.load(CACHE + base + UL + (off + rr[:, None]) * N + nn[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    if _S32:
        sg = load_s32(CACHE + base + UL + VL, off + rr, rm)
    else:
        sg = tl.load(CACHE + base + UL + VL + off + rr, mask=rm, other=0.0).to(tl.float32)

    row = QKV + b * sq
    q = tl.load(row + g * N + nn).to(tl.float32)
    kk = tl.load(row + HK * N + g * N + nn).to(tl.float32)
    v = tl.load(row + 2 * HK * N + h * P + pp).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * scale
    kk = kk * tl.rsqrt(tl.sum(kk * kk, axis=0) + 1e-6)
    x = tl.load(AIN + b * sab + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    d = tl.exp(-tl.exp(tl.load(ALOG + h).to(tl.float32)) * sp)
    beta = tl.sigmoid(tl.load(BIN + b * sab + h).to(tl.float32))

    wk = tl.sum(Vf * kk[None, :], axis=1) * sg
    Sk = tl.sum(wk[:, None] * Uf, axis=0)
    p = beta * (v - d * Sk)
    wq = tl.sum(Vf * q[None, :], axis=1) * sg * d
    y = tl.sum(wq[:, None] * Uf, axis=0) + p * tl.sum(kk * q, axis=0)
    tl.store(Y + b * sy + h * P + pp, y.to(Y.dtype.element_ty))
    pc = PCOL0 + pid
    if _GS2 == 0:  # with a second pass only rp is stored, later (avoids two writes to one address)
        tl.store(PB + pc * P + pp, p)
    if _GS2 != 1:  # with two passes on both sides only rq is stored, later
        if h % _QG == 0:
            tl.store(QB + (pc // _QG) * N + nn, kk)

    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    if _GS2 == 3:
        if gsf != 0:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            ap = ap + ap2
    elif _GS2 == 6:  # flagged heads get up to three passes; the second result is stored
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        pst = p
        if dgk:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            pst = rp
            ap3 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap3[:, None] * Uf, axis=0)
            ap = ap + ap2 + ap3
    elif _GS2 == 5:  # DGKS with a branch: only flagged heads compute the second pass
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        if dgk:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            ap = ap + ap2
    elif _GS2 == 4:  # DGKS: one more pass if the residual norm < original norm / sqrt(2)
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = tl.where(dgk, rp - tl.sum(ap2[:, None] * Uf, axis=0), rp)
        ap = tl.where(dgk, ap + ap2, ap)
    elif _GS2 != 0:
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
        ap = ap + ap2
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * kk[None, :], axis=1)
    rq = kk - tl.sum(aq[:, None] * Vf, axis=0)
    if _GS2 == 1:
        aq2 = tl.sum(Vf * rq[None, :], axis=1)
        rq = rq - tl.sum(aq2[:, None] * Vf, axis=0)
        aq = aq + aq2
    if _GS2 == 3:
        tl.store(PB + pc * P + pp, tl.where(gsf != 0, rp, p))
    elif _GS2 == 6:
        tl.store(PB + pc * P + pp, pst)
    elif _GS2 == 5:
        tl.store(PB + pc * P + pp, rp)
    elif _GS2 == 4:
        if _NOGS:
            tl.store(PB + pc * P + pp, rp)
        else:
            tl.store(PB + pc * P + pp, tl.where(dgk, rp, p))  # not flagged: p (matches the K3 recomputation)
    elif _GS2:  # K3 rebuilds the new direction from PB/QB, so the residual is passed
        tl.store(PB + pc * P + pp, rp)
        if _GS2 == 1:
            tl.store(QB + pc * N + nn, rq)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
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


class HRGdnDecoder(HRGroupDecoder):
    """tab: HRTables(ranks, H=HV, P=V, N=K). NG = k-heads."""

    W_READ = int(os.environ.get("MOLT_GDN_WARPS", "2"))

    def __init__(self, tab, max_seqs, G=6, overlap=False, NG=16, **kw):
        assert tab.P & (tab.P - 1) == 0 and tab.N & (tab.N - 1) == 0
        super().__init__(tab, max_seqs, G=G, overlap=overlap, NG=NG, **kw)
        self.HK = NG
        self.scale = tab.N**-0.5
        import torch as _T

        _mp = os.environ.get("MOLT_GS2_MASK", "")
        if _mp:
            _m = _T.load(_mp)["mask"]
            assert tuple(_m.shape) == (
                self.n_layers,
                self.H,
            ), f"mask shape {tuple(_m.shape)} != {(self.n_layers, self.H)}"
            self._gsm = _m.to(_T.int8).flatten().contiguous().cuda()
            print(f"[MOLT-GS2] mask {_mp}: {int(_m.sum())}/{_m.numel()} heads", flush=True)
        else:
            self._gsm = _T.zeros(1, dtype=_T.int8, device="cuda")
        assert int(os.environ.get("MOLT_GS2", "0")) != 3 or _mp, "MOLT_GS2=3 needs MOLT_GS2_MASK"

    def layer(self, o, cache16, idx, qkv, a_in, b_in, A_log, dt_bias, out):
        t, H, P, N = self.t, self.H, self.P, self.N
        nd = qkv.shape[0]
        M = nd * H
        assert nd <= self.max_seqs
        assert (
            qkv.stride(-1) == 1
            and a_in.stride(0) == b_in.stride(0)
            and a_in.stride(-1) == 1
            and b_in.stride(-1) == 1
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
        _hr_gdn_readout[(M,)](
            qkv,
            qkv.stride(0),
            a_in,
            b_in,
            a_in.stride(0),
            A_log,
            dt_bias,
            idx,
            cache16,
            cache16.stride(0),
            out,
            out.stride(0),
            buf["W"],
            buf["PB"],
            buf["QB"],
            j * M,
            self.scale,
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
            GSM=self._gsm,
            H=H,
            HK=self.HK,
            P=P,
            N=N,
            HPG=H // self.HK,
            KP=16,
            num_warps=self.W_READ,
        )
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
