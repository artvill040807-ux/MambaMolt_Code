#!/usr/bin/env python3
"""Checks and times the fused kernels for rank k.

usage: rank4_check.py [k] [batches]
"""

import sys
import torch
import cupy as cp
import rankk_triton_h as RT
import trunc_k123 as TK
from readout_k1 import readout_k1, trunc_k23

SWEEPS = 6


class TruncK123K(TK.TruncK123):
    """TruncK123 for any rank k"""

    def __init__(self, M, k=4, P=64, N=128, w1=1, w3=1, sweeps=SWEEPS, verbose=False):
        n = k + 1
        dev = "cuda"
        self.M, self.k, self.P, self.N, self.w1, self.w3 = M, k, P, N, w1, w3
        self.KP = max(16, 1 << k.bit_length())  # (k+1)x(k+1) core tile: rank<=15 -> 16, 16..31 -> 32
        self.W = torch.empty(n * n, M, device=dev, dtype=torch.float32)
        self.Uc = torch.empty_like(self.W)
        self.R = torch.empty_like(self.W)
        self.Sv = torch.empty(n, M, device=dev, dtype=torch.float32)
        name = f"jacobi_tpm<{n},{sweeps}>"
        mod = cp.RawModule(code=TK.KSRC, options=("-std=c++14",), name_expressions=[name])
        self.fn = mod.get_function(name)
        if verbose:
            print(
                f"[1] K2 {name} compiled: regs/thread={self.fn.num_regs} spill bytes={self.fn.local_size_bytes}",
                flush=True,
            )
        self._cw, self._cu, self._cr, self._cs = (cp.asarray(t) for t in (self.W, self.Uc, self.R, self.Sv))
        self._grid = ((M + 63) // 64,)


def _test(k, B=2, P=64, N=128, H=128, GL=6):
    dev = "cuda"
    torch.manual_seed(0)
    BH, M = B * H, GL * B * H
    U = torch.linalg.qr(torch.randn(M, P, k, device=dev))[0].transpose(-1, -2).contiguous().half()
    V = torch.linalg.qr(torch.randn(M, N, k, device=dev))[0].transpose(-1, -2).contiguous().half()
    S = (torch.rand(M, k, device=dev) * 5).half()
    Pb = torch.randn(M, P, device=dev) * 0.3
    Qb = torch.randn(M, N, device=dev) * 0.5
    Cb = torch.randn(M, N, device=dev) * 0.5
    Db = 0.5 + 0.5 * torch.rand(M, device=dev)
    rec = lambda U_, S_, V_: torch.einsum('mkp,mk,mkn->mpn', U_.float(), S_.float(), V_.float())

    X = Db[:, None, None] * rec(U, S, V) + Pb[:, :, None] * Qb[:, None, :]
    Xn = torch.linalg.matrix_norm(X).clamp(min=1e-30)
    Ub = torch.linalg.svd(X.double(), full_matrices=False)
    Xbest = ((Ub[0][:, :, :k] * Ub[1][:, None, :k]) @ Ub[2][:, :k, :]).float()
    e_best = (torch.linalg.matrix_norm(X - Xbest) / Xn).mean().item()

    T = TruncK123K(M, k, verbose=True)
    U1, S1, V1 = U.clone(), S.clone(), V.clone()
    RT.trunc_inplace(U1, S1, V1, Pb, Qb, Db, k, SWEEPS)
    U2, S2, V2 = U.clone(), S.clone(), V.clone()
    T(U2, S2, V2, Pb, Qb, Db)
    torch.cuda.synchronize()
    e_tri = (torch.linalg.matrix_norm(X - rec(U1, S1, V1)) / Xn).mean().item()
    e_k = (torch.linalg.matrix_norm(X - rec(U2, S2, V2)) / Xn).mean().item()
    eye = torch.eye(k, device=dev)
    orth = max(
        (U2.float() @ U2.float().transpose(-1, -2) - eye).abs().max().item(),
        (V2.float() @ V2.float().transpose(-1, -2) - eye).abs().max().item(),
    )
    ok1 = abs(e_k - e_best) / e_best <= 0.05 and orth <= 1e-3
    print(
        f"[2] rank {k} err vs X: best {e_best:.3e} | triton_h {e_tri:.3e} | k123 {e_k:.3e} | orth {orth:.1e}"
        f" -> {'PASS' if ok1 else 'FAIL'}",
        flush=True,
    )

    # fusion agreement: readout_k1 + K2K3  vs  RT.readout + K1K2K3
    Tr, Tf = TruncK123K(M, k), TruncK123K(M, k)
    sl = [slice(l * BH, (l + 1) * BH) for l in range(GL)]
    y_ref = torch.cat([RT.readout(U[s], S[s], V[s], Cb[s], Pb[s], Qb[s], Db[s]) for s in sl])
    y_f = torch.cat([readout_k1(U[s], S[s], V[s], Cb[s], Pb[s], Qb[s], Db[s], Tf, s.start, 1) for s in sl])
    U3, S3, V3 = U.clone(), S.clone(), V.clone()
    Tr(U3, S3, V3, Pb, Qb, Db)
    U4, S4, V4 = U.clone(), S.clone(), V.clone()
    trunc_k23(Tf, U4, S4, V4, Pb, Qb)
    torch.cuda.synchronize()
    dy = ((y_f - y_ref).abs().max() / y_ref.abs().max()).item()
    R3, R4 = rec(U3, S3, V3), rec(U4, S4, V4)
    dR = (torch.linalg.matrix_norm(R4 - R3) / torch.linalg.matrix_norm(R3).clamp(min=1e-30)).max().item()
    ok2 = dy < 1e-4 and dR < 1e-3
    print(
        f"[2] fusion rank {k}: rel max |Δy| {dy:.2e} | state recon {dR:.2e} -> {'PASS' if ok2 else 'FAIL'}",
        flush=True,
    )
    return ok1 and ok2


def _bench(k, batches):
    import bench_rankk_fusion as BR
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update as sssu

    L, H, P, N, HPG, GL = BR.L, BR.H, BR.P, BR.N, BR.HPG, BR.GL

    def graphed(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return lambda: g.replay()

    def dense_fn(Bsz):
        d = BR.make_data(Bsz, 4)
        st = torch.empty(L, Bsz, H, P, N, device="cuda", dtype=torch.float16).normal_(0, 0.01)
        dv = [
            dict(
                x=d["x"][l].view(Bsz, H, P),
                dt=d["dt"][l].view(Bsz, H)[:, :, None].expand(Bsz, H, P),
                A=d["A"][l][:, None, None].expand(H, P, N),
                B=d["Bg"][l],
                C=d["Cg"][l],
                D=d["D"][l][:, None].expand(H, P),
                dtb=torch.zeros(H, device="cuda")[:, None].expand(H, P),
            )
            for l in range(L)
        ]

        def f():
            for v, s_ in zip(dv, st):
                sssu(s_, v["x"], v["dt"], v["A"], v["B"], v["C"], D=v["D"], dt_bias=v["dtb"])

        return f, (d, st, dv)

    def rank_fn(Bsz, impl):
        d = BR.make_data(Bsz, k)
        BH, M = Bsz * H, GL * Bsz * H
        groups = []
        for gi in range(BR.NGROUP):
            sl = slice(gi * GL, (gi + 1) * GL)
            U = d["U"][sl].reshape(M, k, P).contiguous()
            S = d["S"][sl].reshape(M, k).contiguous()
            V = d["V"][sl].reshape(M, k, N).contiguous()
            dt = d["dt"][sl].float()
            lay_A = d["A"][sl].float()[:, None, :].expand(GL, Bsz, H).reshape(GL, BH)
            Db = torch.exp(dt * lay_A).reshape(M).contiguous()
            Pb = (dt[..., None] * d["x"][sl].float()).reshape(M, P).contiguous()
            Qb = d["Bg"][sl].float().repeat_interleave(HPG, dim=-2).reshape(M, N).contiguous()
            Cb = d["Cg"][sl].float().repeat_interleave(HPG, dim=-2).reshape(M, N).contiguous()
            T = TruncK123K(M, k) if impl in ("k123", "fused") else None
            layers = [
                (
                    U[l * BH : (l + 1) * BH],
                    S[l * BH : (l + 1) * BH],
                    V[l * BH : (l + 1) * BH],
                    Cb[l * BH : (l + 1) * BH],
                    Pb[l * BH : (l + 1) * BH],
                    Qb[l * BH : (l + 1) * BH],
                    Db[l * BH : (l + 1) * BH],
                    l * BH,
                )
                for l in range(GL)
            ]
            groups.append((T, (U, S, V, Pb, Qb, Db), layers))

        def f():
            for T, g, layers in groups:
                for u, s, v, c, p, q, dd, col0 in layers:
                    if impl == "fused":
                        readout_k1(u, s, v, c, p, q, dd, T, col0, 1)
                    else:
                        RT.readout(u, s, v, c, p, q, dd)
                if impl == "fused":
                    trunc_k23(T, g[0], g[1], g[2], g[3], g[4])
                elif impl == "k123":
                    T(*g)
                else:
                    RT.trunc_inplace(*g, k, 3 if impl == "triton_sw3" else 6)

        return f, (d, groups)

    print(
        f"[3] sequential state update, rank {k} (24 Mamba layers, CUDA graph), ms/token, (x) = vs Dense",
        flush=True,
    )
    for Bsz in batches:
        f, keep = dense_fn(Bsz)
        dg = BR.bench(graphed(f), 50)
        del keep, f
        torch.cuda.empty_cache()
        line = f"batch {Bsz:>4} | Dense {dg:7.3f}"
        for impl in ("triton_sw3", "triton_sw6", "k123", "fused"):
            try:
                f, keep = rank_fn(Bsz, impl)
                rg = BR.bench(graphed(f), 50)
                del keep, f
                torch.cuda.empty_cache()
                line += f" | {impl} {rg:7.3f} ({rg / dg:4.2f}x)"
            except Exception as e:
                line += f" | {impl} ERR {type(e).__name__}: {str(e)[:60]}"
        print(line, flush=True)


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    bs = sys.argv[2] if len(sys.argv) > 2 else "1,8,32,64,128,256"
    if not _test(k):
        print("accuracy/compile FAIL -> timing skipped. Please report the output above.")
        sys.exit(1)
    _bench(k, [int(b) for b in bs.split(",")])
