"""Per-head ranks in one engine: every head reads its rank and offsets from a table."""

import os
import math
import torch
import triton
import triton.language as tl
from rank4_check import TruncK123K

NMETA = 7  # (U, V, S offsets, pool row, W column offset, rank, W stride)


_GS2 = tl.constexpr(int(os.environ.get("MOLT_GS2", "0")))  # 1: GS twice on both sides, 2: value (p) only
_GS2_I = int(os.environ.get("MOLT_GS2", "0"))
_ZM_ON = os.environ.get("MOLT_ZROW_MASK", "0") == "1"
_NOGS = tl.constexpr(int(os.environ.get("MOLT_K3_NOGS", "0")))
assert not int(os.environ.get("MOLT_K3_NOGS", "0")) or _GS2_I in (
    2,
    4,
), "MOLT_K3_NOGS=1 only with MOLT_GS2=2 or 4 (the mode that passes the final residual through the buffer)"
print(
    f"[MOLT-GS2] hr_fused.py: Gram-Schmidt {('once', 'twice (both sides)', 'twice (value only)', 'twice (value only, masked heads only)', 'GS2 on overlap test (DGKS, value only)')[_GS2_I]}",
    flush=True,
)


@triton.jit
def _readout_k1_hr(
    Ub,
    Sb,
    Vb,
    Pbuf,
    Qbuf,
    Wb,
    META,
    C,
    PIN,
    QIN,
    DIN,
    Y,
    GSM,
    P: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
    NM: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    mp = META + h * NM
    ou = tl.load(mp + 0)
    ov = tl.load(mp + 1)
    osg = tl.load(mp + 2)
    row = tl.load(mp + 3)
    wcol = tl.load(mp + 4)
    k = tl.load(mp + 5)
    wM = tl.load(mp + 6)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    Uf = tl.load(Ub + ou + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    Vf = tl.load(Vb + ov + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    sg = tl.load(Sb + osg + r, mask=rm, other=0.0).to(tl.float32)
    c = tl.load(C + h * N + nn).to(tl.float32)
    q = tl.load(QIN + h * N + nn).to(tl.float32)
    p = tl.load(PIN + h * P + pp).to(tl.float32)
    d = tl.load(DIN + h).to(tl.float32)
    # p and q for K3
    if _GS2 == 0:
        tl.store(Pbuf + row * P + pp, p)
    if _GS2 != 1:
        tl.store(Qbuf + row * N + nn, q)

    # readout (= readout_k1._readout_k1)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc
    tl.store(Y + h * P + pp, y)

    # K1: GS coefficients -> core W ((k+1)x(k+1)), into column wcol of that rank's W buffer
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    if _GS2 == 3:  # GS2 only for masked heads, others store the original p (to match the K3 recomputation)
        gsf = tl.load(GSM + h).to(tl.int32)
        if gsf != 0:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            ap = ap + ap2
        tl.store(Pbuf + row * P + pp, tl.where(gsf != 0, rp, p))
    elif _GS2 == 4:  # DGKS: one more GS pass if the remaining length < original length/√2
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = tl.where(dgk, rp - tl.sum(ap2[:, None] * Uf, axis=0), rp)
        ap = tl.where(dgk, ap + ap2, ap)
        if _NOGS:
            tl.store(Pbuf + row * P + pp, rp)  # K3 does no GS: pass the final residual as is
        else:
            tl.store(
                Pbuf + row * P + pp, tl.where(dgk, rp, p)
            )  # if not triggered, the original p (to match the K3 recomputation)
    elif _GS2:
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
        ap = ap + ap2
        tl.store(
            Pbuf + row * P + pp, rp
        )  # so that K3 builds the new direction from the twice-orthogonalized residual
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    if _GS2 == 1:
        aq2 = tl.sum(Vf * rq[None, :], axis=1)
        rq = rq - tl.sum(aq2[:, None] * Vf, axis=0)
        aq = aq + aq2
        tl.store(Qbuf + row * N + nn, rq)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(r[:, None] == r[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    wmask = (r[:, None] < n) & (r[None, :] < n)
    tl.store(Wb + wcol + (r[:, None] * n + r[None, :]).to(tl.int64) * wM, Wt, mask=wmask)


def _rebind_W(T, Wview):
    """Points W of TruncK123K into the shared buffer"""
    T.W = Wview
    try:
        import cupy as cp

        T._cw = cp.asarray(T.W)
    except Exception:
        pass  # CPU test (no cupy)


class HRFused:
    """alloc: {"0": [rank per head], ...}. step_layer(l, p, q, c, d) -> y [B*H, P]"""

    def __init__(
        self,
        alloc,
        B,
        L,
        PE,
        N,
        sweeps=6,
        fdt=torch.float16,
        sdt=torch.float16,
        GL=6,
        graph=True,
        overlap=True,
        dev="cuda",
        num_warps=1,
        warmup=True,
        make_trunc=None,
    ):
        self.B, self.L, self.PE, self.N, self.GL = B, L, PE, N, GL
        self.H = len(alloc["0"])
        self.BH = B * self.H
        self.dev, self.nw, self.fdt, self.sdt = dev, num_warps, fdt, sdt
        self.use_graph, self.overlap = graph and dev == "cuda", overlap and dev == "cuda"
        self.G = math.ceil(L / GL)
        self.nl = [min(GL, L - g * GL) for g in range(self.G)]
        rk = [torch.tensor(alloc[str(l)], dtype=torch.long).repeat(B) for l in range(L)]  # [BH] per layer
        self.rk = rk
        self.ks = [
            sorted({int(x) for l in range(g * GL, g * GL + self.nl[g]) for x in rk[l].tolist()})
            for g in range(self.G)
        ]
        self.kmax = max(max(k) for k in self.ks)
        assert self.kmax <= 15, "KP=16 tile: rank <= 15"

        # pool layout: (group, rank) blocks, then layer, then head
        meta = torch.zeros(L, self.BH, NMETA, dtype=torch.long)
        self.blk = {}  # (g, r) -> dict(M, u0, v0, s0, row0, w0)
        self.seg = {}  # (l, r) -> (head indices [n], first row j0 within the block)
        u0 = v0 = s0 = row0 = w0 = 0
        for g in range(self.G):
            lays = range(g * GL, g * GL + self.nl[g])
            for r in self.ks[g]:
                j = 0
                for l in lays:
                    idx = (rk[l] == r).nonzero().squeeze(1)
                    nr = idx.numel()
                    if nr == 0:
                        continue
                    self.seg[(l, r)] = (idx, j)
                    jj = torch.arange(j, j + nr)
                    meta[l, idx, 0] = u0 + jj * r * PE
                    meta[l, idx, 1] = v0 + jj * r * N
                    meta[l, idx, 2] = s0 + jj * r
                    meta[l, idx, 3] = row0 + jj
                    meta[l, idx, 4] = w0 + jj
                    meta[l, idx, 5] = r
                    j += nr
                M = j
                for l in lays:
                    if (l, r) in self.seg:
                        meta[l, self.seg[(l, r)][0], 6] = M
                self.blk[(g, r)] = dict(M=M, u0=u0, v0=v0, s0=s0, row0=row0, w0=w0)
                u0 += M * r * PE
                v0 += M * r * N
                s0 += M * r
                row0 += M
                w0 += (r + 1) ** 2 * M
        assert (meta[..., 5] > 0).all(), "allocation has rank 0 or missing heads"
        self.meta = meta.to(dev).contiguous()
        self.Ub = torch.zeros(u0, device=dev, dtype=fdt)
        self.Vb = torch.zeros(v0, device=dev, dtype=fdt)
        self.Sb = torch.zeros(s0, device=dev, dtype=sdt)
        self.Pbuf = torch.zeros(row0, PE, device=dev, dtype=torch.float32)
        self.Qbuf = torch.zeros(row0, N, device=dev, dtype=torch.float32)
        self.Wb = torch.zeros(w0, device=dev, dtype=torch.float32)
        self.state_elems = u0 + v0 + s0

        # K2 and K3 per group and rank
        self.T, self.views = {}, {}
        for (g, r), b in self.blk.items():
            M = b["M"]
            T = make_trunc(M, r) if make_trunc else TruncK123K(M, k=r, P=PE, N=N, sweeps=sweeps)
            _rebind_W(T, self.Wb[b["w0"] : b["w0"] + (r + 1) ** 2 * M].view((r + 1) ** 2, M))
            self.T[(g, r)] = T
            self.views[(g, r)] = (
                self.Ub[b["u0"] : b["u0"] + M * r * PE].view(M, r, PE),
                self.Sb[b["s0"] : b["s0"] + M * r].view(M, r),
                self.Vb[b["v0"] : b["v0"] + M * r * N].view(M, r, N),
                self.Pbuf[b["row0"] : b["row0"] + M],
                self.Qbuf[b["row0"] : b["row0"] + M],
            )

        if dev == "cuda":
            self.side = torch.cuda.Stream()
            self.ev_in = [torch.cuda.Event() for _ in range(self.G)]
            self.ev_done = [torch.cuda.Event() for _ in range(self.G)]
        self.pending = [False] * self.G
        self.graphs = [None] * self.G
        if warmup:
            self._warmup()

    # internal
    def _warmup(self):
        g0 = torch.Generator(device="cpu").manual_seed(0)
        rnd = lambda *s: torch.randn(*s, generator=g0).to(self.dev)
        self.Ub.copy_(rnd(self.Ub.numel()) * 0.1)
        self.Vb.copy_(rnd(self.Vb.numel()) * 0.1)
        self.Sb.fill_(1)
        c, p, q = rnd(self.BH, self.N), rnd(self.BH, self.PE), rnd(self.BH, self.N)
        d = torch.ones(self.BH, device=self.dev)
        for l in range(self.L):
            self.readout(l, p, q, c, d)
            g, s = divmod(l, self.GL)
            if s == self.nl[g] - 1:
                self._trunc_body(g)
        if self.dev == "cuda":
            torch.cuda.synchronize()
            if self.use_graph:
                for g in range(self.G):
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        self._trunc_body(g)
                    self.graphs[g] = gr
                torch.cuda.synchronize()

    def _trunc_body(self, g):
        for r in self.ks[g]:
            T = self.T[(g, r)]
            U, S, V, Pb, Qb = self.views[(g, r)]
            T.k2()
            T.k3(U, S, V, Pb, Qb, self._zrow_slice(Pb))

    # public API
    def _gsrow(self, l):
        """MOLT_GS2=3: mask of layer l flattened in b*H + h order, int8 [BH]"""
        if not hasattr(self, "_gsm_rows"):
            mp = os.environ.get("MOLT_GS2_MASK", "")
            self._gsm_rows = None
            self._gsm_dummy = torch.zeros(1, dtype=torch.int8, device=self.dev)
            if mp:
                m = torch.load(mp)["mask"]
                L = len(self.meta)
                assert tuple(m.shape) == (L, self.H), f"mask shape {tuple(m.shape)} != {(L, self.H)}"
                self._gsm_rows = [
                    m[i].to(torch.int8).repeat(self.BH // self.H).contiguous().to(self.dev) for i in range(L)
                ]
                print(f"[MOLT-GS2] hr_fused mask {mp}: {int(m.sum())}/{m.numel()} heads", flush=True)
            assert _GS2_I != 3 or mp, "MOLT_GS2=3 requires MOLT_GS2_MASK"
        return self._gsm_rows[l] if self._gsm_rows is not None else self._gsm_dummy

    def _zrow_prep(self):
        """MOLT_ZROW_MASK=1: mask value per pool row (by the pool row number in the readout META)"""
        assert os.environ.get("MOLT_GS2_MASK"), "MOLT_ZROW_MASK=1 requires MOLT_GS2_MASK"
        z = torch.zeros(self.Pbuf.shape[0], dtype=torch.int8, device=self.dev)
        for l in range(len(self.meta)):
            z[self.meta[l][:, 3].long()] = self._gsrow(l)
        self._zrows = z
        print(
            f"[MOLT-ZROW] hr_fused: τ and V zeroing only for masked heads ({int(z.sum())}/{z.numel()} pool rows)",
            flush=True,
        )

    def _zrow_slice(self, Pb):
        if not _ZM_ON:
            return None
        assert hasattr(self, "_zrows"), "_zrows not prepared yet (check the CUDA graph capture order)"
        r0 = (Pb.data_ptr() - self.Pbuf.data_ptr()) // (self.Pbuf.stride(0) * self.Pbuf.element_size())
        return self._zrows[r0 : r0 + Pb.shape[0]]

    def readout(self, l, p, q, c, d):
        """p [BH,PE], q, c [BH,N], d [BH] -> y [BH,PE]. Also fills W, Pb and Qb"""
        if _ZM_ON and not hasattr(self, "_zrows"):
            self._zrow_prep()
        y = torch.empty(self.BH, self.PE, device=self.dev, dtype=torch.float32)
        _readout_k1_hr[(self.BH,)](
            self.Ub,
            self.Sb,
            self.Vb,
            self.Pbuf,
            self.Qbuf,
            self.Wb,
            self.meta[l],
            c,
            p,
            q,
            d,
            y,
            self._gsrow(l),
            P=self.PE,
            N=self.N,
            KP=16,
            NM=NMETA,
            num_warps=self.nw,
        )
        return y

    def trunc(self, g):
        """truncation of group g (for benchmarks; the caller handles streams)"""
        self._trunc_body(g)

    def _trunc(self, g):
        if self.use_graph:
            self.graphs[g].replay()
        else:
            self._trunc_body(g)

    def step_layer(self, l, p, q, c, d):
        g, s = divmod(l, self.GL)
        if self.dev == "cuda":
            main = torch.cuda.current_stream()
            if s == 0 and self.pending[g]:
                main.wait_event(self.ev_done[g])
                self.pending[g] = False
        y = self.readout(l, p, q, c, d)
        if s == self.nl[g] - 1:
            if self.overlap:
                self.ev_in[g].record(main)
                self.side.wait_event(self.ev_in[g])
                with torch.cuda.stream(self.side):
                    self._trunc(g)
                    self.ev_done[g].record(self.side)
                self.pending[g] = True
            else:
                self._trunc(g)
        return y

    def sync(self):
        if self.dev == "cuda":
            torch.cuda.synchronize()
        self.pending = [False] * self.G

    def set_state(self, l, U, S, V):
        """U [BH, kmax, PE], S [BH, kmax], V [BH, kmax, N]; each head keeps its own rank"""
        g = l // self.GL
        for r in self.ks[g]:
            if (l, r) not in self.seg:
                continue
            idx, j0 = self.seg[(l, r)]
            i = idx.to(U.device)
            n = idx.numel()
            Uv, Sv, Vv, _, _ = self.views[(g, r)]
            Uv[j0 : j0 + n].copy_(U[i, :r])
            Sv[j0 : j0 + n].copy_(S[i, :r])
            Vv[j0 : j0 + n].copy_(V[i, :r])

    def get_state(self, l):
        """for checking: per-head (U, S, V) of layer l, zero-padded to kmax as [BH, kmax, ...] fp32"""
        g = l // self.GL
        U = torch.zeros(self.BH, self.kmax, self.PE, device=self.dev)
        S = torch.zeros(self.BH, self.kmax, device=self.dev)
        V = torch.zeros(self.BH, self.kmax, self.N, device=self.dev)
        for r in self.ks[g]:
            if (l, r) not in self.seg:
                continue
            idx, j0 = self.seg[(l, r)]
            i = idx.to(self.dev)
            n = idx.numel()
            Uv, Sv, Vv, _, _ = self.views[(g, r)]
            U[i, :r] = Uv[j0 : j0 + n].float()
            S[i, :r] = Sv[j0 : j0 + n].float()
            V[i, :r] = Vv[j0 : j0 + n].float()
        return U, S, V

    def describe(self):
        cnt = {}
        for (g, r), b in self.blk.items():
            cnt[r] = cnt.get(r, 0) + b["M"]
        avg = sum(r * m for r, m in cnt.items()) / sum(cnt.values())
        dense = self.L * self.BH * self.PE * self.N
        return (
            f"mean rank {avg:.2f} | pool "
            + ", ".join(f"r{r}×{m} rows" for r, m in sorted(cnt.items()))
            + f" | state elements {self.state_elems / dense * 100:.1f}% of dense"
        )
