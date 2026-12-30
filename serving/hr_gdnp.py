"""RWT for Gated DeltaNet. S = U Sg V with V P V^T = I, one extra product P k per token."""

import os
import torch
import triton
import triton.language as tl
from hr_store import _S32, _SR, _SX, load_s32, store_s32, sr16
from hr_store import put_s
import hr_dec
from hr_dec import HRGroupDecoder
from hr_k3p import launch_k3p
from hr_k3gp import launch_k3gp

assert (
    os.environ.get("MOLT_GS2") == "4" and os.environ.get("MOLT_K3_NOGS") == "1"
), "hr_gdnp needs MOLT_GS2=4 MOLT_K3_NOGS=1"
assert os.environ.get("HR_QB_GRP", "1") in ("", "1"), "hr_gdnp keeps one key row per head: HR_QB_GRP=1"
assert os.environ.get("MOLT_K3_COEF", "0") in (
    "",
    "0",
), "hr_gdnp: the K3 reads PA[0] as a run-time zero, so MOLT_K3_COEF must be off"
assert (
    os.environ.get("HR_K23", "0") != "1" and os.environ.get("HR_K3C", "1") == "1"
), "hr_gdnp supports the K3c and K3G paths only"


@triton.jit
def _hr_gdnp_readout(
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
    PKB,
    LAM,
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
    pk = tl.load(PKB + ((g * ND + b) * HPG + h % HPG) * N + nn)  # P k (k not normalized yet)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * scale
    ik = tl.rsqrt(tl.sum(kk * kk, axis=0) + 1e-6)
    kk = kk * ik
    pk = pk * ik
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

    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)  # value side: DGKS as before
    ap2 = tl.sum(Uf * rp[None, :], axis=1)
    rp = tl.where(dgk, rp - tl.sum(ap2[:, None] * Uf, axis=0), rp)
    ap = tl.where(dgk, ap + ap2, ap)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    tl.store(PB + pc * P + pp, rp)

    aq = tl.sum(Vf * pk[None, :], axis=1)  # key side in the P metric
    rq = kk - tl.sum(aq[:, None] * Vf, axis=0)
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


def load_metric(path, L, H, N, HPG, dev):
    """P per head, mean diagonal 1. Returns P^1/2, P^-1/2 [L, H, N, N] and P grouped by key head"""
    m = torch.load(path, map_location="cpu")
    F, Fi = m["F"].double(), m["Fi"].double()
    assert tuple(F.shape) == (L, H, N, N), tuple(F.shape)
    P = F @ F.transpose(-1, -2)
    c = torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    assert bool((c > 0).all()) and bool(torch.isfinite(c).all())
    F, Fi, P = F / c.sqrt(), Fi * c.sqrt(), P / c
    PC = P.view(L, H // HPG, HPG, N, N).permute(0, 1, 3, 2, 4).reshape(L, H // HPG, N, HPG * N)
    ev = torch.linalg.eigvalsh(P)
    LAM = torch.stack([ev[..., 0].clamp_min(0), ev[..., -1]], -1)
    print(
        f"[MOLT-METRIC-P] {path} | ridge {m.get('ridge')} | scale {c.min().item():.2e}~{c.max().item():.2e} -> 1 | eig {ev[..., 0].min().item():.1e}~{ev[..., -1].max().item():.1e} | max |V| entry <= {Fi.norm(dim=-1).max().item():.1f}",
        flush=True,
    )
    return tuple(z.float().to(dev).contiguous() for z in (F, Fi, PC, LAM))


def handoff_p(dec, topk_svd, final_states, idx, cache16, o):
    """dense state -> weighted top-k SVD of S P^1/2 -> store U, Sg and V = Vt P^-1/2"""
    pk, P, N, H, RT = dec.t.pack[o], dec.P, dec.N, dec.H, dec.t.RT[o]
    dev = final_states.device
    for c0 in range(0, final_states.shape[0], hr_dec.HO_CHUNK):
        X, ix = final_states[c0 : c0 + hr_dec.HO_CHUNK], idx[c0 : c0 + hr_dec.HO_CHUNK]
        n = X.shape[0]
        U, S, V = (
            torch.zeros(n, H, 16, P, device=dev),
            torch.zeros(n, H, 16, device=dev),
            torch.zeros(n, H, 16, N, device=dev),
        )
        for heads, k in ((pk["small"], 8), (pk["big"], pk["kbig"])):
            if heads and n:
                hh = torch.tensor(heads, device=dev)
                u, s, v = topk_svd(
                    torch.matmul(X[:, hh], dec.F[o][hh]), k, oversample=(16 if k <= 8 else 32) - k
                )
                U[:, hh, :k], S[:, hh, :k], V[:, hh, :k] = u, s, torch.matmul(v, dec.Fi[o][hh])
        rh, rj = pk["rows_h"], pk["rows_j"]
        cache16[ix, : RT * P] = U[:, rh, rj].reshape(n, -1).half()
        cache16[ix, RT * P : RT * (P + N)] = V[:, rh, rj].reshape(n, -1).half()
        put_s(cache16, ix, RT * (P + N), S[:, rh, rj])


class HRGdnDecoder(HRGroupDecoder):
    """tab: HRTables(ranks, H=HV, P=V, N=K). NG = k-heads."""

    W_READ = int(os.environ.get("MOLT_GDN_WARPS", "2"))

    def __init__(self, tab, max_seqs, G=6, overlap=False, NG=16, **kw):
        assert tab.P & (tab.P - 1) == 0 and tab.N & (tab.N - 1) == 0
        super().__init__(tab, max_seqs, G=G, overlap=overlap, NG=NG, **kw)
        assert not getattr(self, "defer", False) and not getattr(
            self, "skip_last", False
        ), "hr_gdnp: MOLT_DEFER / MOLT_SKIP_LAST not supported"
        self.HK, self.scale = NG, tab.N**-0.5
        assert all(
            float(x["PA"].abs().max()) == 0.0 for x in self.bufs
        ), "hr_gdnp: PA must stay zero (hr_k3p uses PA[0] as 0)"
        self.F, self.Fi, self.PC, self.LAM = load_metric(
            os.path.expanduser(os.environ["MOLT_METRIC"]), tab.L, tab.H, tab.N, tab.H // NG, "cuda"
        )

    def pk(self, o, qkv):
        """P k for all value heads, [key head, request, value head in group, N], k not normalized"""
        k = qkv[:, self.HK * self.N : 2 * self.HK * self.N].view(-1, self.HK, self.N).transpose(0, 1)
        return torch.bmm(k.to(torch.float32, memory_format=torch.contiguous_format), self.PC[o])

    def _truncate(self, buf, nd, M, gs, ge):
        old = hr_dec.launch_k3c, hr_dec.launch_k3g  # K3 with V in the P metric, for this decoder only
        hr_dec.launch_k3c, hr_dec.launch_k3g = launch_k3p, launch_k3gp
        try:
            super()._truncate(buf, nd, M, gs, ge)
        finally:
            hr_dec.launch_k3c, hr_dec.launch_k3g = old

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
        _hr_gdnp_readout[(M,)](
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
            self.pk(o, qkv),
            self.LAM,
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
