"""Truncation in three kernels: K1 (core matrix), K2 (Jacobi SVD), K3 (rotation and store)."""

import os
import os, sys

os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
import torch, triton
import triton.language as tl
import cupy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
KSRC = open(os.path.join(HERE, "proto_jacobi_tpm.py")).read().split("KSRC = r'''", 1)[1].split("'''", 1)[0]


_ZROW = tl.constexpr(int(os.environ.get("MOLT_ZROW", "0")))
_ZTOL = tl.constexpr(float(os.environ.get("MOLT_ZROW_TOL", "1e-7")))
_ZROW_V = tl.constexpr(int(os.environ.get("MOLT_ZROW_V", "0")))  # 1: also zero the V row of empty slots
_ZMASK_I = int(os.environ.get("MOLT_ZROW_MASK", "0"))
_ZMASK = tl.constexpr(_ZMASK_I)  # 1: τ and V zeroing only for masked rows (ZM array)
_K3_NOGS = tl.constexpr(
    int(os.environ.get("MOLT_K3_NOGS", "0"))
)  # 1: K3 does not redo GS (normalizes the final residual passed by the readout as is)
print(
    f"[MOLT-K3] trunc_k123.py: K3 GS {'none (readout residual as is)' if int(os.environ.get('MOLT_K3_NOGS', '0')) else 'once'}",
    flush=True,
)
print(
    f"[MOLT-ZROW] kernels/trunc_k123.py: {'singular value < ' + str(_ZTOL) + ' x max -> empty row' if _ZROW else 'off'}",
    flush=True,
)
print(
    f"[MOLT-ZROW] trunc_k123.py: zero V too = {os.environ.get('MOLT_ZROW_V', '0')}, masked heads only = {_ZMASK_I}",
    flush=True,
)


@triton.jit
def _k1(U, V, PB, QB, DB, S, W, M, k: tl.constexpr, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    Uf = tl.load(U + pid * k * P + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    Vf = tl.load(V + pid * k * N + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    decay = tl.load(DB + pid).to(tl.float32)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    dg = tl.where(rm, decay * sg, 0.0)
    Wt = tl.where(r[:, None] == r[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    wmask = (r[:, None] < n) & (r[None, :] < n)
    tl.store(W + (r[:, None] * n + r[None, :]).to(tl.int64) * M + pid, Wt, mask=wmask)


@triton.jit
def _k3(
    U, V, S, PB, QB, Uc, R, Sin, M, ZM, k: tl.constexpr, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    cm = c < n
    sv = tl.load(Sin + c.to(tl.int64) * M + pid, mask=cm, other=3.0e38)
    mn = tl.min(sv, axis=0)
    m = tl.min(tl.where(sv == mn, c, 1000), axis=0)
    keep = cm & (c != m)
    dst = c - (c > m).to(tl.int32)

    # U side: GS direction + Un = Uc^T [U; ep], one pass over U rows
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    rp = p
    accu = tl.zeros([KP, P], tl.float32)
    for r in tl.static_range(k):
        Ur = tl.load(U + pid * k * P + r * P + pp).to(tl.float32)
        if _K3_NOGS == 0:
            ap = tl.sum(Ur * p, axis=0)
            rp = rp - ap * Ur
        ucol = tl.load(Uc + (r * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
        accu += ucol[:, None] * Ur[None, :]
    bp2 = tl.sqrt(tl.sum(rp * rp, axis=0))
    ep = rp * tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
    ucol = tl.load(Uc + (k * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
    accu += ucol[:, None] * ep[None, :]
    nu = tl.sqrt(tl.sum(accu * accu, axis=1))
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    if _ZROW:
        smax = tl.max(tl.where(cm, sv, 0.0), axis=0)
        live = sv > _ZTOL * smax
        if _ZMASK:
            live = live | (tl.load(ZM + pid).to(tl.int32) == 0)  # rows outside the mask are not emptied
        iu = tl.where(live, iu, 0.0)
    tl.store(
        U + pid * k * P + dst[:, None] * P + pp[None, :],
        (accu * iu[:, None]).to(U.dtype.element_ty),
        mask=keep[:, None] & (pp[None, :] < P),
    )

    # V side
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    rq = q
    accv = tl.zeros([KP, N], tl.float32)
    for r in tl.static_range(k):
        Vr = tl.load(V + pid * k * N + r * N + nn).to(tl.float32)
        aq = tl.sum(Vr * q, axis=0)
        rq = rq - aq * Vr
        rcol = tl.load(R + (r * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
        accv += rcol[:, None] * Vr[None, :]
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 / tl.maximum(bq2, 1e-30), 0.0)
    rcol = tl.load(R + (k * n + c).to(tl.int64) * M + pid, mask=cm, other=0.0)
    accv += rcol[:, None] * eq[None, :]
    nv = tl.sqrt(tl.sum(accv * accv, axis=1))
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
    if _ZROW:
        if _ZROW_V:
            iv = tl.where(live, iv, 0.0)
    tl.store(
        V + pid * k * N + dst[:, None] * N + nn[None, :],
        (accv * iv[:, None]).to(V.dtype.element_ty),
        mask=keep[:, None] & (nn[None, :] < N),
    )
    _sst = sv * nu * nv
    if _ZROW:
        _sst = tl.where(live, _sst, 0.0)
    tl.store(S + pid * k + dst, _sst.to(S.dtype.element_ty), mask=keep)


_STREAMS = {}


def _cp_stream():
    import warnings

    ptr = torch.cuda.current_stream().cuda_stream
    st = _STREAMS.get(ptr)
    if st is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            st = cp.cuda.ExternalStream(ptr)
        _STREAMS[ptr] = st
    return st


class TruncK123:
    def __init__(self, M, k=8, P=64, N=128, w1=1, w3=1, verbose=True):
        assert k == 8, "K2 is 9x9 only"
        dev = "cuda"
        self.M, self.k, self.P, self.N, self.w1, self.w3 = M, k, P, N, w1, w3
        self.KP = 16
        self.W = torch.empty(81, M, device=dev, dtype=torch.float32)
        self.Uc = torch.empty_like(self.W)
        self.R = torch.empty_like(self.W)
        self.Sv = torch.empty(9, M, device=dev, dtype=torch.float32)
        mod = cp.RawModule(code=KSRC, options=("-std=c++14",), name_expressions=["jacobi_tpm<9,6>"])
        self.fn = mod.get_function("jacobi_tpm<9,6>")
        if verbose:
            print(
                f"[K2] regs/thread={self.fn.num_regs} local(spill) bytes/thread={self.fn.local_size_bytes}",
                flush=True,
            )
        self._cw, self._cu, self._cr, self._cs = (cp.asarray(t) for t in (self.W, self.Uc, self.R, self.Sv))
        self._grid = ((M + 63) // 64,)

    def k1(self, U, S, V, Pb, Qb, Db):
        _k1[(self.M,)](
            U, V, Pb, Qb, Db, S, self.W, self.M, k=self.k, P=self.P, N=self.N, KP=self.KP, num_warps=self.w1
        )

    def k2(self):
        with _cp_stream():
            self.fn(self._grid, (64,), (self._cw, self._cu, self._cr, self._cs, cp.int32(self.M)))

    def k3(self, U, S, V, Pb, Qb, ZM=None):
        if "ZM" in getattr(
            _k3, "arg_names", ()
        ):  # this file's _k3 (with CGS2=1 it is replaced by another _k3 -> path below)
            assert not (
                _ZMASK_I and ZM is None
            ), "MOLT_ZROW_MASK=1 but no ZM (supported only on the fused HR path)"
            if ZM is None:
                if not hasattr(self, "_zdummy"):
                    self._zdummy = torch.zeros(1, dtype=torch.int8, device=self.W.device)
                ZM = self._zdummy
            _k3[(self.M,)](
                U,
                V,
                S,
                Pb,
                Qb,
                self.Uc,
                self.R,
                self.Sv,
                self.M,
                ZM,
                k=self.k,
                P=self.P,
                N=self.N,
                KP=self.KP,
                num_warps=self.w3,
            )
        else:
            assert not _ZMASK_I, "MOLT_ZROW_MASK=1 only with CGS2=0"
            _k3[(self.M,)](
                U,
                V,
                S,
                Pb,
                Qb,
                self.Uc,
                self.R,
                self.Sv,
                self.M,
                k=self.k,
                P=self.P,
                N=self.N,
                KP=self.KP,
                num_warps=self.w3,
            )

    def __call__(self, U, S, V, Pb, Qb, Db):
        self.k1(U, S, V, Pb, Qb, Db)
        self.k2()
        self.k3(U, S, V, Pb, Qb)


if __name__ == "__main__":
    import rankk_triton_h as RT

    dev = "cuda"
    k, P, N, H, GS = 8, 64, 128, 128, 6
    torch.manual_seed(0)

    def make_inputs(M):
        U = torch.linalg.qr(torch.randn(M, P, k, device=dev))[0].transpose(-1, -2).contiguous().half()
        V = torch.linalg.qr(torch.randn(M, N, k, device=dev))[0].transpose(-1, -2).contiguous().half()
        S = (torch.rand(M, k, device=dev) * 5).half()
        Pb = torch.randn(M, P, device=dev) * 0.3
        Qb = torch.randn(M, N, device=dev) * 0.5
        Db = 0.5 + 0.5 * torch.rand(M, device=dev)
        return U, S, V, Pb, Qb, Db

    def recon(U, S, V):
        return torch.einsum('mkp,mk,mkn->mpn', U.float(), S.float(), V.float())

    # accuracy: same inputs, v2 vs K123
    Ma = GS * 2 * H  # B=2 -> 1536 matrices
    U0, S0, V0, Pb, Qb, Db = make_inputs(Ma)
    X = Db[:, None, None] * recon(U0, S0, V0) + Pb[:, :, None] * Qb[:, None, :]
    Xn = torch.linalg.matrix_norm(X).clamp(min=1e-30)
    Ub = torch.linalg.svd(X.double(), full_matrices=False)
    Xbest = ((Ub[0][:, :, :k] * Ub[1][:, None, :k]) @ Ub[2][:, :k, :]).float()
    e_best = torch.linalg.matrix_norm(X - Xbest) / Xn

    U2, S2, V2 = U0.clone(), S0.clone(), V0.clone()
    RT.trunc_inplace(U2, S2, V2, Pb, Qb, Db, k, 6)
    U3, S3, V3 = U0.clone(), S0.clone(), V0.clone()
    T = TruncK123(Ma)
    T(U3, S3, V3, Pb, Qb, Db)
    torch.cuda.synchronize()
    R2, R3 = recon(U2, S2, V2), recon(U3, S3, V3)
    e2 = torch.linalg.matrix_norm(X - R2) / Xn
    e3 = torch.linalg.matrix_norm(X - R3) / Xn
    d23 = torch.linalg.matrix_norm(R3 - R2) / Xn
    eye = torch.eye(k, device=dev)
    orth = max(
        (U3.float() @ U3.float().transpose(-1, -2) - eye).abs().max().item(),
        (V3.float() @ V3.float().transpose(-1, -2) - eye).abs().max().item(),
    )
    rel = (e3.mean() - e2.mean()).abs() / e2.mean()
    ok_acc = bool(rel <= 0.05 and d23.mean() <= 1e-3 and orth <= 1e-3)
    print(f"\n[accuracy] {Ma} matrices (random orthonormal U/V, same input for v2 and K123)")
    print(
        f"  err vs X   : best-rank-k {e_best.mean():.3e} | v2 {e2.mean():.3e} | K123 {e3.mean():.3e}  (K123 vs v2: {rel:.2%})"
    )
    print(f"  recon diff K123 vs v2 : mean {d23.mean():.2e} max {d23.max():.2e}")
    print(f"  U/V orthonormality max: {orth:.2e}")
    print(f"  -> accuracy {'PASS' if ok_acc else 'FAIL'} (|rel|<=5%, diff mean<=1e-3, orth<=1e-3)")

    # timing
    def ev_time(fn, it=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(it):
            fn()
        e.record()
        e.synchronize()
        return s.elapsed_time(e) / it

    print(f"\n[timing] per 6-layer group, ms (x4 = per token). K1/K3 warps tuned at B=64 only.")
    best_w = None
    ok_spd = True
    rows = []
    for B in (64, 16, 1):
        Mg = GS * B * H
        U, S, V, Pb, Qb, Db = make_inputs(Mg)
        T = TruncK123(Mg, verbose=False)
        if B == 64:
            t1 = {w: (setattr(T, 'w1', w), ev_time(lambda: T.k1(U, S, V, Pb, Qb, Db)))[1] for w in (1, 2, 4)}
            t3 = {w: (setattr(T, 'w3', w), ev_time(lambda: T.k3(U, S, V, Pb, Qb)))[1] for w in (1, 2, 4)}
            best_w = (min(t1, key=t1.get), min(t3, key=t3.get))
            print(f"  warps sweep (B=64): K1 {t1} -> {best_w[0]} | K3 {t3} -> {best_w[1]}")
        T.w1, T.w3 = best_w
        T(U, S, V, Pb, Qb, Db)  # compile warm
        tv2 = ev_time(lambda: RT.trunc_inplace(U, S, V, Pb, Qb, Db, k, 6))
        tk1 = ev_time(lambda: T.k1(U, S, V, Pb, Qb, Db))
        tk2 = ev_time(lambda: T.k2())
        tk3 = ev_time(lambda: T.k3(U, S, V, Pb, Qb))
        tall = ev_time(lambda: T(U, S, V, Pb, Qb, Db))
        rows.append((B, tv2, tk1, tk2, tk3, tall))
        if B >= 16:
            ok_spd &= (tall / tv2) <= (1 / 1.4)
    print(
        f"  {'B':>3} | {'v2':>7} | {'K1':>6} | {'K2':>6} | {'K3':>6} | {'K1+2+3 (end-to-end)':>20} | speedup"
    )
    for B, tv2, tk1, tk2, tk3, tall in sorted(rows):
        print(
            f"  {B:3d} | {tv2:7.3f} | {tk1:6.3f} | {tk2:6.3f} | {tk3:6.3f} | {tall:20.3f} | {tv2/tall:5.2f}x"
        )
    t64 = [r for r in rows if r[0] == 64][0][5]
    print(f"  -> speed {'PASS' if ok_spd else 'FAIL'} (criterion: total <= v2/1.4 at B>=16)")
    print(
        f"  -> reference: B=64 total {t64:.2f} ms/group vs e2e-1.05x budget 4.8 ms ({'inside' if t64 <= 4.8 else 'outside'})"
    )
    print(
        "  note: K2 launch goes through CuPy (python overhead included); B=1 is launch-bound, do not interpret."
    )
