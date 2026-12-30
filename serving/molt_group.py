"""Truncation of a group of layers at once, optionally overlapped with the next layers."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
import triton
import triton.language as tl
import cupy as cp

from molt_kernels import _molt_readout
from trunc_kn import TruncKn as TruncK123, _cp_stream

_ZROW = tl.constexpr(int(os.environ.get("MOLT_ZROW", "0")))
_ZTOL = tl.constexpr(
    float(os.environ.get("MOLT_ZROW_TOL", "1e-7"))
)  # zero a row when its singular value is below tolerance x the largest
print(
    f"[MOLT-ZROW] molt_group.py: {'singular value < ' + str(_ZTOL) + ' x max -> empty row' if _ZROW else 'off'}",
    flush=True,
)


@triton.jit
def _molt_k3c(
    CACHE,
    SS,
    IDX,
    PB,
    QB,
    Uc,
    R,
    Sin,
    COL0,
    MS,
    H: tl.constexpr,
    k: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    mat = COL0 + pid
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
    sv = tl.load(Sin + c.to(tl.int64) * MS + mat, mask=cm, other=3.0e38)
    mn = tl.min(sv, axis=0)
    m = tl.min(tl.where(sv == mn, c, 1000), axis=0)
    keep = cm & (c != m) & valid
    dst = c - (c > m).to(tl.int32)

    p = tl.load(PB + mat * P + pp, mask=pm, other=0.0).to(tl.float32)
    rp = p
    accu = tl.zeros([KP, PE], tl.float32)
    for r in tl.static_range(k):
        Ur = tl.load(U + r * P + pp, mask=pm, other=0.0).to(tl.float32)
        ap = tl.sum(Ur * p, axis=0)
        rp = rp - ap * Ur
        ucol = tl.load(Uc + (r * n + c).to(tl.int64) * MS + mat, mask=cm, other=0.0)
        accu += ucol[:, None] * Ur[None, :]
    bp2 = tl.sqrt(tl.sum(rp * rp, axis=0))
    ep = rp * tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
    ucol = tl.load(Uc + (k * n + c).to(tl.int64) * MS + mat, mask=cm, other=0.0)
    accu += ucol[:, None] * ep[None, :]
    nu = tl.sqrt(tl.sum(accu * accu, axis=1))
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    if _ZROW:
        smax = tl.max(tl.where(cm, sv, 0.0), axis=0)
        live = sv > _ZTOL * smax
        iu = tl.where(live, iu, 0.0)
    tl.store(
        U + dst[:, None] * P + pp[None, :],
        (accu * iu[:, None]).to(U.dtype.element_ty),
        mask=keep[:, None] & (pp[None, :] < P),
    )

    q = tl.load(QB + mat * N + nn).to(tl.float32)
    rq = q
    accv = tl.zeros([KP, N], tl.float32)
    for r in tl.static_range(k):
        Vr = tl.load(V + r * N + nn).to(tl.float32)
        aq = tl.sum(Vr * q, axis=0)
        rq = rq - aq * Vr
        rcol = tl.load(R + (r * n + c).to(tl.int64) * MS + mat, mask=cm, other=0.0)
        accv += rcol[:, None] * Vr[None, :]
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 / tl.maximum(bq2, 1e-30), 0.0)
    rcol = tl.load(R + (k * n + c).to(tl.int64) * MS + mat, mask=cm, other=0.0)
    accv += rcol[:, None] * eq[None, :]
    nv = tl.sqrt(tl.sum(accv * accv, axis=1))
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
    tl.store(
        V + dst[:, None] * N + nn[None, :],
        (accv * iv[:, None]).to(V.dtype.element_ty),
        mask=keep[:, None] & (nn[None, :] < N),
    )
    sst = sv * nu * nv
    if _ZROW:
        sst = tl.where(live, sst, 0.0)
    tl.store(S + dst, sst.to(S.dtype.element_ty), mask=keep)


class MoltGroupDecoder:
    """layers addressed by Mamba ordinal o (0..n_layers-1, execution order)."""

    def __init__(self, max_seqs, n_layers, G=6, overlap=False, mtarget=None, H=128, k=8, P=64, N=128, NG=8):
        assert 1 <= k <= 15
        self.H, self.k, self.P, self.N, self.HPG = H, k, P, N, H // NG
        self.G, self.overlap, self.max_seqs, self.n_layers = G, overlap, max_seqs, n_layers
        self.mtarget = int(mtarget or os.environ.get("MOLT_MTARGET", "49152"))
        self.msolo = int(os.environ.get("MOLT_SOLO_M", "16384"))  # M >= this: per-layer (GPU already full)
        self.skip_last = (
            os.environ.get("MOLT_SKIP_LAST", "0") == "1"
        )  # timing only: drop last group truncation (upper bound)
        cap = max(self.mtarget, max_seqs * H)
        self.cap = cap
        self.bufs = []
        for i in range(2):
            self.bufs.append(
                dict(
                    T=TruncK123(cap, k=k, P=P, N=N, w1=1, w3=1, verbose=(i == 0)),
                    PB=torch.empty(cap, P, device="cuda", dtype=torch.float32),
                    QB=torch.empty(cap, N, device="cuda", dtype=torch.float32),
                    pending=[],
                )
            )
        self.side = torch.cuda.Stream() if overlap else None
        self.ev = [torch.cuda.Event(), torch.cuda.Event()] if overlap else None

    def g_eff(self, M):
        return 1 if M >= self.msolo else max(1, min(self.G, self.mtarget // M))

    def layer(self, o, cache16, idx, x, dt, dt_bias, A, Dsk, Bm, Cm, out):
        H, k, P, N = self.H, self.k, self.P, self.N
        nd = x.shape[0]
        M = nd * H
        assert nd <= self.max_seqs
        Ge = self.g_eff(M)
        g, j = divmod(o, Ge)
        Gg = min(Ge, self.n_layers - g * Ge)
        MS = Gg * M
        assert MS <= self.cap
        buf = self.bufs[g % 2]
        if j == 0:
            buf["pending"] = []
            if self.overlap and g >= 2:  # buffer set reused: group g-2 must be done
                torch.cuda.current_stream().wait_event(self.ev[g % 2])
        T = buf["T"]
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
            buf["PB"],
            buf["QB"],
            MS,
            j * M,
            H=H,
            k=k,
            P=P,
            PE=triton.next_power_of_2(P),
            N=N,
            HPG=self.HPG,
            KP=16,
            num_warps=1,
        )
        buf["pending"].append((cache16, idx, j))
        if j == Gg - 1 and not (self.skip_last and g * Ge + Gg == self.n_layers):
            if self.overlap:
                self.side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.side):
                    self._truncate(buf, M, MS)
                    self.ev[g % 2].record(self.side)
            else:
                self._truncate(buf, M, MS)
        if self.overlap and o == self.n_layers - 1:
            torch.cuda.current_stream().wait_stream(self.side)

    def _truncate(self, buf, M, MS):
        T = buf["T"]
        with _cp_stream():
            T.fn(((MS + 63) // 64,), (64,), (T._cw, T._cu, T._cr, T._cs, cp.int32(MS)))
        for cache16, idx, j in buf["pending"]:
            _molt_k3c[(M,)](
                cache16,
                cache16.stride(0),
                idx,
                buf["PB"],
                buf["QB"],
                T.Uc,
                T.R,
                T.Sv,
                j * M,
                MS,
                H=self.H,
                k=self.k,
                P=self.P,
                PE=triton.next_power_of_2(self.P),
                N=self.N,
                KP=16,
                num_warps=1,
            )
