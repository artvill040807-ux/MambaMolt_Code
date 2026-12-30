"""Uniform-rank decode kernel for Gated DeltaNet.

S' = a S + u k^T, u = beta (v - a S k), o = S' q
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
import triton
import triton.language as tl

from molt_group import MoltGroupDecoder

_GS2 = tl.constexpr(
    int(os.environ.get("MOLT_GS2", "0"))
)  # 1: Gram-Schmidt twice (keeps the new direction orthogonal)
print(
    f"[MOLT-GS2] molt_gdn.py: Gram-Schmidt {'twice (value+key)' if _GS2 == 1 else 'twice (value only)' if _GS2 == 2 else 'once'}",
    flush=True,
)


@triton.jit
def _gdn_readout(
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
    MS,
    COL0,
    scale,
    H: tl.constexpr,
    HK: tl.constexpr,
    k: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // H
    h = pid % H
    g = h // HPG  # k/q head of this v-head
    slot = tl.load(IDX + b).to(tl.int64)
    slot = tl.maximum(slot, 0)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    UL = H * k * P
    VL = H * k * N
    base = slot * SS
    Uf = tl.load(CACHE + base + h * (k * P) + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    Vf = tl.load(
        CACHE + base + UL + h * (k * N) + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0
    ).to(tl.float32)
    sg = tl.load(CACHE + base + UL + VL + h * k + r, mask=rm, other=0.0).to(tl.float32)

    row = QKV + b * sq
    q = tl.load(row + g * N + nn).to(tl.float32)
    kk = tl.load(row + HK * N + g * N + nn).to(tl.float32)
    v = tl.load(row + 2 * HK * N + h * P + pp).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * scale
    kk = kk * tl.rsqrt(tl.sum(kk * kk, axis=0) + 1e-6)
    x = tl.load(AIN + b * sab + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)  # softplus (beta 1, threshold 20)
    d = tl.exp(-tl.exp(tl.load(ALOG + h).to(tl.float32)) * sp)  # alpha (decay)
    beta = tl.sigmoid(tl.load(BIN + b * sab + h).to(tl.float32))

    # delta rule: u = beta (v - d S k),  y = d S q + u (k.q)   with S = U^T diag(sg) V
    wk = tl.sum(Vf * kk[None, :], axis=1) * sg
    Sk = tl.sum(wk[:, None] * Uf, axis=0)
    p = beta * (v - d * Sk)
    wq = tl.sum(Vf * q[None, :], axis=1) * sg * d
    y = tl.sum(wq[:, None] * Uf, axis=0) + p * tl.sum(kk * q, axis=0)
    tl.store(Y + b * sy + h * P + pp, y.to(Y.dtype.element_ty))
    col = COL0 + pid
    if _GS2 == 0:  # with GS2, only rp is stored later (avoids two writes to the same address)
        tl.store(PB + col * P + pp, p)
    if _GS2 != 1:  # with GS2 on both sides, only rq is stored later (avoids two writes to the same address)
        tl.store(QB + col * N + nn, kk)

    # K1: Gram-Schmidt coefficients -> (k+1)x(k+1) core W
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    if _GS2:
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
    if _GS2:  # K3 rebuilds the new direction from PB/QB, so pass the GS2 residual
        tl.store(PB + col * P + pp, rp)
        if _GS2 == 1:
            tl.store(QB + col * N + nn, rq)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(r[:, None] == r[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    wmask = (r[:, None] < n) & (r[None, :] < n)
    tl.store(W + (r[:, None] * n + r[None, :]).to(tl.int64) * MS + col, Wt, mask=wmask)


class GdnGroupDecoder(MoltGroupDecoder):
    """H value heads, P = head_v_dim, N = head_k_dim, NG key heads"""

    W_READ = int(os.environ.get("MOLT_GDN_WARPS", "2"))

    def __init__(self, max_seqs, n_layers, G=6, overlap=False, H=32, k=8, P=128, N=128, NG=16):
        assert P & (P - 1) == 0 and N & (N - 1) == 0, "GDN head dims must be powers of 2"
        super().__init__(max_seqs, n_layers, G=G, overlap=overlap, H=H, k=k, P=P, N=N, NG=NG)
        self.HK = NG
        self.scale = N**-0.5

    def layer(self, o, cache16, idx, qkv, a_in, b_in, A_log, dt_bias, out):
        """qkv [nd, 2*HK*N + H*P], a_in, b_in [nd, H], out [nd, H, P]"""
        H, k, P, N = self.H, self.k, self.P, self.N
        nd = qkv.shape[0]
        M = nd * H
        assert nd <= self.max_seqs, f"decode rows {nd} > MOLT_MAX_SEQS"
        assert (
            qkv.stride(-1) == 1
            and a_in.stride(0) == b_in.stride(0)
            and a_in.stride(-1) == 1
            and b_in.stride(-1) == 1
        )
        Ge = self.g_eff(M)
        g, j = divmod(o, Ge)
        Gg = min(Ge, self.n_layers - g * Ge)
        MS = Gg * M
        assert MS <= self.cap
        buf = self.bufs[g % 2]
        if j == 0:
            buf["pending"] = []
            if self.overlap and g >= 2:
                torch.cuda.current_stream().wait_event(self.ev[g % 2])
        T = buf["T"]
        _gdn_readout[(M,)](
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
            T.W,
            buf["PB"],
            buf["QB"],
            MS,
            j * M,
            self.scale,
            H=H,
            HK=self.HK,
            k=k,
            P=P,
            N=N,
            HPG=H // self.HK,
            KP=16,
            num_warps=self.W_READ,
        )
        buf["pending"].append((cache16, idx, j))
        if j == Gg - 1:
            if self.overlap:
                self.side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.side):
                    self._truncate(buf, M, MS)
                    self.ev[g % 2].record(self.side)
            else:
                self._truncate(buf, M, MS)
        if self.overlap and o == self.n_layers - 1:
            torch.cuda.current_stream().wait_stream(self.side)
