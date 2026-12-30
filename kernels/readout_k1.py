#!/usr/bin/env python3
"""Readout and core matrix in one kernel, so U and V are read once."""

import sys
import torch
import triton
import triton.language as tl
import rankk_triton_h as RT
from trunc_k123 import TruncK123


@triton.jit
def _readout_k1(
    U, S, V, C, PB, QB, DB, Y, W, M, col0, k: tl.constexpr, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    Uf = tl.load(U + pid * k * P + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    Vf = tl.load(V + pid * k * N + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    c = tl.load(C + pid * N + nn).to(tl.float32)
    q = tl.load(QB + pid * N + nn).to(tl.float32)
    p = tl.load(PB + pid * P + pp).to(tl.float32)
    d = tl.load(DB + pid).to(tl.float32)

    # readout (= rankk_triton_h._readout_pqd)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc
    tl.store(Y + pid * P + pp, y)

    # K1 (= trunc_k123._k1): GS coefficients -> core W, reusing U/V in registers
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(r[:, None] == r[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    wmask = (r[:, None] < n) & (r[None, :] < n)
    col = col0 + pid
    tl.store(W + (r[:, None] * n + r[None, :]).to(tl.int64) * M + col, Wt, mask=wmask)


def readout_k1(U, S, V, C, p, q, d, T, col0, num_warps=4):
    """U [BH,k,P], S [BH,k], V [BH,k,N], C, q [BH,N], p [BH,P], d [BH] -> y [BH,P]. W goes to T.W[:, col0:]"""
    BH, k, P = U.shape
    N = V.shape[-1]
    y = torch.empty(BH, P, device=U.device, dtype=torch.float32)
    _readout_k1[(BH,)](
        U,
        S,
        V,
        C,
        p,
        q,
        d,
        y,
        T.W,
        T.M,
        col0,
        k=k,
        P=P,
        N=N,
        KP=max(16, 1 << k.bit_length()),
        num_warps=num_warps,
    )  # tile: rank<=15 -> 16, 16..31 -> 32
    return y


def trunc_k23(T, U, S, V, Pb, Qb):
    """runs only K2 + K3 when W has already been filled by readout_k1"""
    T.k2()
    T.k3(U, S, V, Pb, Qb)


# [1] accuracy
def _test(B=4, k=8, P=64, N=128, H=128, GL=6):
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
    sl = [slice(l * BH, (l + 1) * BH) for l in range(GL)]

    Tr, Tf = TruncK123(M, verbose=False), TruncK123(M, verbose=False)
    y_ref = torch.cat([RT.readout(U[s], S[s], V[s], Cb[s], Pb[s], Qb[s], Db[s]) for s in sl])
    Tr.k1(U, S, V, Pb, Qb, Db)
    y_f = torch.cat([readout_k1(U[s], S[s], V[s], Cb[s], Pb[s], Qb[s], Db[s], Tf, s.start) for s in sl])
    torch.cuda.synchronize()
    dy = ((y_f - y_ref).abs().max() / y_ref.abs().max()).item()
    dW = ((Tf.W - Tr.W).abs().max() / Tr.W.abs().max()).item()

    U1, S1, V1 = U.clone(), S.clone(), V.clone()
    U2, S2, V2 = U.clone(), S.clone(), V.clone()
    Tr(U1, S1, V1, Pb, Qb, Db)
    trunc_k23(Tf, U2, S2, V2, Pb, Qb)  # fused W + K2+K3
    torch.cuda.synchronize()
    rec = lambda U_, S_, V_: torch.einsum('mkp,mk,mkn->mpn', U_.float(), S_.float(), V_.float())
    R1, R2 = rec(U1, S1, V1), rec(U2, S2, V2)
    dR = (torch.linalg.matrix_norm(R2 - R1) / torch.linalg.matrix_norm(R1).clamp(min=1e-30)).max().item()
    ok = dy < 1e-4 and dW < 1e-4 and dR < 1e-3
    print(
        f"[1] accuracy ({M} heads): rel max |Δy| {dy:.2e} | |ΔW| {dW:.2e} | state recon {dR:.2e}"
        f"  -> {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


# [2] sequential timing
def _bench(batches):
    import bench_rankk_fusion as BR
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update as sssu

    L, H, P, N, HPG, GL = BR.L, BR.H, BR.P, BR.N, BR.HPG, BR.GL
    k = 8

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

    def rank_fn(Bsz, fused, nw):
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
            T = TruncK123(M, verbose=False)  # separate W/Uc/R buffers per group
            layers = []
            for l in range(GL):
                s_ = slice(l * BH, (l + 1) * BH)
                layers.append((U[s_], S[s_], V[s_], Cb[s_], Pb[s_], Qb[s_], Db[s_], l * BH))
            groups.append((T, (U, S, V, Pb, Qb, Db), layers))

        def f():  # actual model order: per group, readout x6 -> truncation
            for T, g, layers in groups:
                for u, s, v, c, p, q, dd, col0 in layers:
                    if fused:
                        readout_k1(u, s, v, c, p, q, dd, T, col0, nw)
                    else:
                        RT.readout(u, s, v, c, p, q, dd)
                if fused:
                    trunc_k23(T, g[0], g[1], g[2], g[3], g[4])
                else:
                    T(*g)

        return f, (d, groups)

    print(
        "[2] sequential state update, rank 8 (24 Mamba layers, CUDA graph), ms/token, (x) = vs Dense",
        flush=True,
    )
    for Bsz in batches:
        f, keep = dense_fn(Bsz)
        dg = BR.bench(graphed(f), 50)
        del keep, f
        torch.cuda.empty_cache()
        line = f"batch {Bsz:>4} | Dense {dg:7.3f}"
        base = None
        for name, fused, nw in (
            ("k123", False, 4),
            ("fused_w4", True, 4),
            ("fused_w2", True, 2),
            ("fused_w1", True, 1),
        ):
            try:
                f, keep = rank_fn(Bsz, fused, nw)
                rg = BR.bench(graphed(f), 50)
                del keep, f
                torch.cuda.empty_cache()
                base = rg if name == "k123" else base
                extra = f" {base / rg:4.2f}x faster" if (fused and base) else ""
                line += f" | {name} {rg:7.3f} ({rg / dg:4.2f}x{extra})"
            except Exception as e:
                line += f" | {name} ERR {type(e).__name__}: {str(e)[:60]}"
        print(line, flush=True)


if __name__ == "__main__":
    ok = _test()
    if not ok:
        print("accuracy FAIL -> timing skipped. Please report the numbers above.")
        sys.exit(1)
    bs = sys.argv[1] if len(sys.argv) > 1 else "1,8,32,64,128,256"
    _bench([int(b) for b in bs.split(",")])
