#!/usr/bin/env python3
"""Latency of the rank-k update with different kernel fusions."""

import argparse, json, os
import torch
import triton
import triton.language as tl

L, H, P, N, G = 24, 128, 64, 128, 8
HPG = H // G
GL = 6
NGROUP = L // GL
dev = "cuda"


def np2(v):
    return max(2, triton.next_power_of_2(v))


@triton.jit
def _readout_fused(
    U, S, V, X, DT, A, D, BG, CG, Y, k, Bsz, H, HPG, G, P: tl.constexpr, N: tl.constexpr, KP: tl.constexpr
):
    pid = tl.program_id(0)
    h = pid % H
    row = pid // H
    lay = row // Bsz
    g = h // HPG
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    rm = r < k
    Uf = tl.load(U + pid * k * P + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    Vf = tl.load(V + pid * k * N + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    x = tl.load(X + pid * P + pp).to(tl.float32)
    q = tl.load(BG + (row * G + g) * N + nn).to(tl.float32)
    c = tl.load(CG + (row * G + g) * N + nn).to(tl.float32)
    dt = tl.load(DT + pid).to(tl.float32)
    a_h = tl.load(A + lay * H + h).to(tl.float32)
    d_h = tl.load(D + lay * H + h).to(tl.float32)
    decay = tl.exp(dt * a_h)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * decay
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + (dt * qc + d_h) * x
    tl.store(Y + pid * P + pp, y)


@triton.jit
def _trunc_fused(
    U,
    S,
    V,
    X,
    DT,
    A,
    BG,
    UO,
    SO,
    VO,
    k,
    Bsz,
    H,
    HPG,
    G,
    P: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
    SWEEPS: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % H
    row = pid // H
    lay = row // Bsz
    g = h // HPG
    r = tl.arange(0, KP)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    n = k + 1
    rm = r < k
    Uf = tl.load(U + pid * k * P + r[:, None] * P + pp[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    Vf = tl.load(V + pid * k * N + r[:, None] * N + nn[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    sg = tl.load(S + pid * k + r, mask=rm, other=0.0).to(tl.float32)
    x = tl.load(X + pid * P + pp).to(tl.float32)
    q = tl.load(BG + (row * G + g) * N + nn).to(tl.float32)
    dt = tl.load(DT + pid).to(tl.float32)
    a_h = tl.load(A + lay * H + h).to(tl.float32)
    decay = tl.exp(dt * a_h)
    p = dt * x

    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    okp = bp > 1e-30
    ep = rp * tl.where(okp, 1.0 / tl.maximum(bp, 1e-30), 0.0)
    bp = tl.where(okp, bp, 0.0)

    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    okq = bq > 1e-30
    eq = rq * tl.where(okq, 1.0 / tl.maximum(bq, 1e-30), 0.0)
    bq = tl.where(okq, bq, 0.0)

    Ua = tl.where(r[:, None] == k, ep[None, :], Uf)
    Va = tl.where(r[:, None] == k, eq[None, :], Vf)
    av = tl.where(r == k, bp, ap)
    bv = tl.where(r == k, bq, aq)

    cidx = r
    dg = tl.where(rm, decay * sg, 0.0)
    W = tl.where(r[:, None] == cidx[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    R = tl.where((r[:, None] == cidx[None, :]) & (r[:, None] < n), 1.0, 0.0)

    for sw in range(SWEEPS):
        for i in range(0, n - 1):
            for j in range(i + 1, n):
                mi = cidx[None, :] == i
                mj = cidx[None, :] == j
                wi = tl.sum(tl.where(mi, W, 0.0), axis=1)
                wj = tl.sum(tl.where(mj, W, 0.0), axis=1)
                ri = tl.sum(tl.where(mi, R, 0.0), axis=1)
                rj = tl.sum(tl.where(mj, R, 0.0), axis=1)
                al = tl.sum(wi * wi, axis=0)
                be = tl.sum(wj * wj, axis=0)
                ga = tl.sum(wi * wj, axis=0)
                rot = tl.abs(ga) > 1e-36
                zeta = (be - al) / (2.0 * tl.where(rot, ga, 1.0))
                sgn = tl.where(zeta >= 0, 1.0, -1.0)
                t = sgn / (tl.abs(zeta) + tl.sqrt(1.0 + zeta * zeta))
                cs = 1.0 / tl.sqrt(1.0 + t * t)
                sn = cs * t
                cs = tl.where(rot, cs, 1.0)
                sn = tl.where(rot, sn, 0.0)
                W = tl.where(mi, (cs * wi - sn * wj)[:, None], W)
                W = tl.where(mj, (sn * wi + cs * wj)[:, None], W)
                R = tl.where(mi, (cs * ri - sn * rj)[:, None], R)
                R = tl.where(mj, (sn * ri + cs * rj)[:, None], R)

    Sv = tl.sqrt(tl.sum(W * W, axis=0))
    m = tl.argmin(tl.where(cidx < n, Sv, 3.0e38), axis=0)
    inv = tl.where(Sv > 0, 1.0 / tl.where(Sv > 0, Sv, 1.0), 0.0)
    Uc = W * inv[None, :]

    for j in range(0, n):
        mj = cidx[None, :] == j
        ucj = tl.sum(tl.where(mj, Uc, 0.0), axis=1)
        rcj = tl.sum(tl.where(mj, R, 0.0), axis=1)
        urow = tl.sum(ucj[:, None] * Ua, axis=0)
        vrow = tl.sum(rcj[:, None] * Va, axis=0)
        nu = tl.sqrt(tl.sum(urow * urow, axis=0))
        nv = tl.sqrt(tl.sum(vrow * vrow, axis=0))
        sj = tl.sum(tl.where(cidx == j, Sv, 0.0), axis=0)
        iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
        iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
        keep = j != m
        dst = j - (j > m).to(tl.int32)
        tl.store(UO + pid * k * P + dst * P + pp, (urow * iu).to(UO.dtype.element_ty), mask=(pp < P) & keep)
        tl.store(VO + pid * k * N + dst * N + nn, (vrow * iv).to(VO.dtype.element_ty), mask=(nn < N) & keep)
        tl.store(SO + pid * k + dst, (sj * nu * nv).to(SO.dtype.element_ty), mask=keep)


def readout_fused(U, S, V, x, dt, A, D, Bg, Cg, Bsz, k, y):
    _readout_fused[(U.shape[0],)](
        U, S, V, x, dt, A, D, Bg, Cg, y, k, Bsz, H, HPG, G, P=P, N=N, KP=np2(k), num_warps=4
    )


def trunc_fused(U, S, V, x, dt, A, Bg, Uo, So, Vo, Bsz, k, sweeps):
    _trunc_fused[(U.shape[0],)](
        U,
        S,
        V,
        x,
        dt,
        A,
        Bg,
        Uo,
        So,
        Vo,
        k,
        Bsz,
        H,
        HPG,
        G,
        P=P,
        N=N,
        KP=np2(k + 1),
        SWEEPS=sweeps,
        num_warps=int(os.environ.get('TRUNC_WARPS', '4')),
    )


def readout_eager(U, S, V, x, dt, A, D, Bg, Cg, Bsz):
    q = Bg.repeat_interleave(HPG, dim=-2).reshape(-1, N).float()
    c = Cg.repeat_interleave(HPG, dim=-2).reshape(-1, N).float()
    dtf = dt.float()
    lay_A = A.float().reshape(-1, 1, H).expand(-1, Bsz, H).reshape(-1)
    lay_D = D.float().reshape(-1, 1, H).expand(-1, Bsz, H).reshape(-1)
    decay = torch.exp(dtf * lay_A)
    w = torch.einsum("mkn,mn->mk", V.float(), c) * S.float() * decay[:, None]
    y = torch.einsum("mk,mkp->mp", w, U.float())
    return y + (dtf * (q * c).sum(-1) + lay_D)[:, None] * x.float()


def rr_schedule(n):
    pl = list(range(n))
    rounds = []
    for _ in range(n - 1):
        rounds.append([(pl[i], pl[n - 1 - i]) for i in range(n // 2)])
        pl = [pl[0]] + [pl[-1]] + pl[1:-1]
    return rounds


def make_sched(k):
    n = (k + 1) + ((k + 1) % 2)
    return [
        (torch.tensor([a for a, _ in rd], device=dev), torch.tensor([b for _, b in rd], device=dev))
        for rd in rr_schedule(n)
    ]


def jacobi_rr(K, sweeps, sched):
    Mb, n, _ = K.shape
    npad = n + (n % 2)
    W = torch.zeros(Mb, n, npad, device=K.device, dtype=K.dtype)
    W[:, :, :n] = K
    R = torch.eye(npad, device=K.device, dtype=K.dtype).expand(Mb, npad, npad).clone()
    for _ in range(sweeps):
        for ii, jj in sched:
            Wi, Wj = W[:, :, ii], W[:, :, jj]
            Ri, Rj = R[:, :, ii], R[:, :, jj]
            al = (Wi * Wi).sum(1)
            be = (Wj * Wj).sum(1)
            ga = (Wi * Wj).sum(1)
            rot = ga.abs() > 1e-36
            zeta = (be - al) / (2.0 * torch.where(rot, ga, torch.ones_like(ga)))
            sgn = torch.where(zeta >= 0, 1.0, -1.0)
            t = sgn / (zeta.abs() + torch.sqrt(1.0 + zeta * zeta))
            cs = torch.rsqrt(1.0 + t * t)
            sn = cs * t
            cs = torch.where(rot, cs, torch.ones_like(cs))
            sn = torch.where(rot, sn, torch.zeros_like(sn))
            cs, sn = cs[:, None, :], sn[:, None, :]
            W = W.index_copy(2, ii, cs * Wi - sn * Wj).index_copy(2, jj, sn * Wi + cs * Wj)
            R = R.index_copy(2, ii, cs * Ri - sn * Rj).index_copy(2, jj, sn * Ri + cs * Rj)
    Sv = W.norm(dim=1)
    order = Sv.argsort(dim=-1, descending=True)
    Sv = Sv.gather(-1, order)
    W = W.gather(2, order[:, None, :].expand(-1, n, -1))
    R = R.gather(2, order[:, None, :].expand(-1, npad, -1))
    Uc = W / torch.where(Sv > 0, Sv, torch.ones_like(Sv))[:, None, :]
    return Uc, Sv, R[:, :n, :]


def trunc_torch(U, S, V, x, dt, A, Bg, Bsz, k, svd="jacobi", sweeps=6, sched=None):
    Uf, Vf = U.float(), V.float()
    q = Bg.repeat_interleave(HPG, dim=-2).reshape(-1, N).float()
    lay_A = A.float().reshape(-1, 1, H).expand(-1, Bsz, H).reshape(-1)
    dtf = dt.float()
    decay = torch.exp(dtf * lay_A)
    p = dtf[:, None] * x.float()

    def gs(F, v):
        a = torch.einsum("mkd,md->mk", F, v)
        rr = v - torch.einsum("mk,mkd->md", a, F)
        b = rr.norm(dim=-1)
        ok = b > 1e-30
        e = rr / b.clamp_min(1e-30)[:, None] * ok[:, None]
        return a, b * ok, e

    ap, bp, ep = gs(Uf, p)
    aq, bq, eq = gs(Vf, q)
    Ua = torch.cat([Uf, ep[:, None]], 1)
    Va = torch.cat([Vf, eq[:, None]], 1)
    a = torch.cat([ap, bp[:, None]], 1)
    b = torch.cat([aq, bq[:, None]], 1)
    dg = torch.cat([decay[:, None] * S.float(), torch.zeros_like(bp)[:, None]], 1)
    K = torch.diag_embed(dg) + a[:, :, None] * b[:, None, :]
    if svd == "torch":
        Uc, Sv, Vh = torch.linalg.svd(K)
        Rc = Vh.mT
    else:
        Uc, Sv, Rc = jacobi_rr(K, sweeps, sched)
    Un = torch.einsum("mij,mip->mjp", Uc[:, :, :k], Ua)
    Vn = torch.einsum("mij,mip->mjp", Rc[:, :, :k], Va)
    nu, nv = Un.norm(dim=-1), Vn.norm(dim=-1)
    Sn = Sv[:, :k] * nu * nv
    Un = Un / nu.clamp_min(1e-30)[..., None]
    Vn = Vn / nv.clamp_min(1e-30)[..., None]
    return Un.half(), Sn.half(), Vn.half()


def make_data(Bsz, k, orthonormal=False, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    M = L * Bsz * H
    if orthonormal:
        Uq, _ = torch.linalg.qr(torch.randn(M, P, k, device=dev, generator=g))
        Vq, _ = torch.linalg.qr(torch.randn(M, N, k, device=dev, generator=g))
        U, V = Uq.mT.contiguous(), Vq.mT.contiguous()
    else:
        U = torch.randn(M, k, P, device=dev, generator=g)
        U = U / U.norm(dim=-1, keepdim=True)
        V = torch.randn(M, k, N, device=dev, generator=g)
        V = V / V.norm(dim=-1, keepdim=True)
    sig = (
        10.0
        * torch.exp(-0.5 * torch.arange(k, device=dev))
        * (0.5 + torch.rand(M, k, device=dev, generator=g))
    )
    return dict(
        U=U.half().view(L, Bsz * H, k, P),
        S=sig.half().view(L, Bsz * H, k),
        V=V.half().view(L, Bsz * H, k, N),
        x=torch.randn(L, Bsz * H, P, device=dev, generator=g).half(),
        dt=(0.01 + 0.09 * torch.rand(L, Bsz * H, device=dev, generator=g)).half(),
        A=-(0.5 + 8.0 * torch.rand(L, H, device=dev, generator=g)),
        D=torch.randn(L, H, device=dev, generator=g),
        Bg=(0.5 * torch.randn(L, Bsz, G, N, device=dev, generator=g)).half(),
        Cg=(0.5 * torch.randn(L, Bsz, G, N, device=dev, generator=g)).half(),
    )


def gslice(d, key, gi):
    t = d[key][gi * GL : (gi + 1) * GL]
    if key == "U":
        return t.reshape(-1, t.shape[-2], P)
    if key == "V":
        return t.reshape(-1, t.shape[-2], N)
    if key == "S":
        return t.reshape(-1, t.shape[-1])
    if key == "x":
        return t.reshape(-1, P)
    if key == "dt":
        return t.reshape(-1)
    if key in ("Bg", "Cg"):
        return t.reshape(-1, G, N)
    return t.contiguous()


def bench(fn, iters, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def recon(U, S, V):
    return torch.einsum("mkp,mk,mkn->mpn", U.float(), S.float(), V.float())


def correctness(k, sweeps):
    print(f"\n[correctness] k={k}, sweeps={sweeps}, Bsz=2, group 0 ({GL} layers)")
    d = make_data(2, k, orthonormal=True, seed=1)
    U, S, V = gslice(d, "U", 0), gslice(d, "S", 0), gslice(d, "V", 0)
    x, dt, A, D = gslice(d, "x", 0), gslice(d, "dt", 0), gslice(d, "A", 0), gslice(d, "D", 0)
    Bg, Cg = gslice(d, "Bg", 0), gslice(d, "Cg", 0)

    y_ref = readout_eager(U, S, V, x, dt, A, D, Bg, Cg, 2)
    y = torch.empty_like(y_ref)
    readout_fused(U, S, V, x, dt, A, D, Bg, Cg, 2, k, y)
    err = ((y - y_ref).norm(dim=-1) / y_ref.norm(dim=-1)).max().item()
    print(f"  readout  fused vs eager : max rel err {err:.3e}")

    lay_A = A.float().reshape(-1, 1, H).expand(-1, 2, H).reshape(-1)
    decay = torch.exp(dt.float() * lay_A)
    q = Bg.repeat_interleave(HPG, dim=-2).reshape(-1, N).float()
    p = dt.float()[:, None] * x.float()
    Hpre = decay[:, None, None] * recon(U, S, V) + p[:, :, None] * q[:, None, :]
    Uu, Ss, Vh = torch.linalg.svd(Hpre, full_matrices=False)
    best = torch.einsum("mpk,mk,mkn->mpn", Uu[:, :, :k], Ss[:, :k], Vh[:, :k])
    tail = ((Hpre - best).norm(dim=(1, 2)) / Hpre.norm(dim=(1, 2))).mean().item()

    outs = {}
    outs["torch_svd"] = trunc_torch(U, S, V, x, dt, A, Bg, 2, k, svd="torch")
    outs["torch_jacobi"] = trunc_torch(
        U, S, V, x, dt, A, Bg, 2, k, svd="jacobi", sweeps=sweeps, sched=make_sched(k)
    )
    Uo, So, Vo = torch.empty_like(U), torch.empty_like(S), torch.empty_like(V)
    trunc_fused(U, S, V, x, dt, A, Bg, Uo, So, Vo, 2, k, sweeps)
    outs["triton_fused"] = (Uo, So, Vo)

    ref = recon(*outs["torch_svd"])
    print(f"  truncation tail energy (|Hpre - best_k| / |Hpre|): mean {tail:.3e}")
    for name, (a, b, c) in outs.items():
        Rk = recon(a, b, c)
        e_best = (Rk - best).norm(dim=(1, 2)) / best.norm(dim=(1, 2))
        e_ref = (Rk - ref).norm(dim=(1, 2)) / ref.norm(dim=(1, 2))
        print(
            f"  {name:13s}: vs best-rank-k mean {e_best.mean().item():.3e} max {e_best.max().item():.3e} | "
            f"vs torch_svd mean {e_ref.mean().item():.3e} max {e_ref.max().item():.3e}"
        )
    del d
    torch.cuda.empty_cache()


def run_batch(Bsz, k, sweeps, iters, has_dense, sssu):
    d = make_data(Bsz, k)
    res = {"batch": Bsz}

    if has_dense:
        st = torch.randn(L, Bsz, H, P, N, device=dev, dtype=torch.float16) * 0.01
        dv = []
        for l in range(L):
            dv.append(
                dict(
                    x=d["x"][l].view(Bsz, H, P),
                    dt=d["dt"][l].view(Bsz, H)[:, :, None].expand(Bsz, H, P),
                    A=d["A"][l][:, None, None].expand(H, P, N),
                    B=d["Bg"][l],
                    C=d["Cg"][l],
                    D=d["D"][l][:, None].expand(H, P),
                    dtb=torch.zeros(H, device=dev)[:, None].expand(H, P),
                )
            )

        def dense_tok():
            for l in range(L):
                v = dv[l]
                sssu(st[l], v["x"], v["dt"], v["A"], v["B"], v["C"], D=v["D"], dt_bias=v["dtb"])

        res["dense"] = bench(dense_tok, iters)
        del st, dv
        torch.cuda.empty_cache()
    else:
        res["dense"] = float("nan")

    y = torch.empty(Bsz * H, P, device=dev, dtype=torch.float32)

    def ro_eager_tok():
        for l in range(L):
            readout_eager(
                d["U"][l],
                d["S"][l],
                d["V"][l],
                d["x"][l],
                d["dt"][l],
                d["A"][l : l + 1],
                d["D"][l : l + 1],
                d["Bg"][l],
                d["Cg"][l],
                Bsz,
            )

    def ro_fused_tok():
        for l in range(L):
            readout_fused(
                d["U"][l],
                d["S"][l],
                d["V"][l],
                d["x"][l],
                d["dt"][l],
                d["A"][l : l + 1],
                d["D"][l : l + 1],
                d["Bg"][l],
                d["Cg"][l],
                Bsz,
                k,
                y,
            )

    res["ro_eager"] = bench(ro_eager_tok, iters)
    res["ro_fused"] = bench(ro_fused_tok, iters)

    sched = make_sched(k)
    gin = [{key: gslice(d, key, gi) for key in ("U", "S", "V", "x", "dt", "A", "Bg")} for gi in range(NGROUP)]
    gout = [
        dict(U=torch.empty_like(g_["U"]), S=torch.empty_like(g_["S"]), V=torch.empty_like(g_["V"]))
        for g_ in gin
    ]

    def body(gi):
        g_ = gin[gi]
        Un, Sn, Vn = trunc_torch(
            g_["U"],
            g_["S"],
            g_["V"],
            g_["x"],
            g_["dt"],
            g_["A"],
            g_["Bg"],
            Bsz,
            k,
            svd="jacobi",
            sweeps=sweeps,
            sched=sched,
        )
        gout[gi]["U"].copy_(Un)
        gout[gi]["S"].copy_(Sn)
        gout[gi]["V"].copy_(Vn)

    graphs, pool = [], None
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for gi in range(NGROUP):
            for _ in range(2):
                body(gi)
    torch.cuda.current_stream().wait_stream(s)
    for gi in range(NGROUP):
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, pool=pool):
            body(gi)
        pool = gr.pool()
        graphs.append(gr)

    def tr_graph_tok():
        for gr in graphs:
            gr.replay()

    res["tr_graph"] = bench(tr_graph_tok, iters)

    def tr_fused_tok():
        for gi in range(NGROUP):
            g_ = gin[gi]
            o = gout[gi]
            trunc_fused(
                g_["U"],
                g_["S"],
                g_["V"],
                g_["x"],
                g_["dt"],
                g_["A"],
                g_["Bg"],
                o["U"],
                o["S"],
                o["V"],
                Bsz,
                k,
                sweeps,
            )

    res["tr_fused"] = bench(tr_fused_tok, iters)

    res["state_MB_dense"] = 2 * L * Bsz * H * P * N * 2 / 1e6
    res["state_MB_rankk"] = 3 * L * Bsz * H * k * (P + N + 1) * 2 / 1e6

    del graphs, gin, gout, d, y
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--sweeps", type=int, default=6)
    ap.add_argument("--batches", type=str, default="1,2,4,8,16,32,64,128")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--skip_correctness", action="store_true")
    ap.add_argument("--out", type=str, default=os.path.expanduser("results/rankk_fusion_bench"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print(f"GPU: {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    print(f"L={L} H={H} P={P} N={N} G={G} | rank={a.rank} sweeps={a.sweeps}")

    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update as sssu

        has_dense = True
    except Exception as e:
        print(f"[warn] mamba_ssm import failed ({e}); dense baseline skipped")
        sssu, has_dense = None, False

    if not a.skip_correctness:
        correctness(a.rank, a.sweeps)

    rows = []
    hdr = (
        f"\n{'batch':>5} | {'dense':>8} | {'ro_eager':>8} {'ro_fused':>8} {'x':>5} | "
        f"{'tr_graph':>8} {'tr_fused':>8} {'x':>5} | {'unfused':>8} {'fused':>8} | "
        f"{'stMB_d':>8} {'stMB_r':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for b in [int(v) for v in a.batches.split(",")]:
        try:
            r = run_batch(b, a.rank, a.sweeps, a.iters, has_dense, sssu)
        except torch.cuda.OutOfMemoryError:
            print(f"{b:5d} | OOM, stop")
            torch.cuda.empty_cache()
            break
        r["unfused"] = r["ro_eager"] + r["tr_graph"]
        r["fused"] = r["ro_fused"] + r["tr_fused"]
        rows.append(r)
        print(
            f"{b:5d} | {r['dense']:8.3f} | {r['ro_eager']:8.3f} {r['ro_fused']:8.3f} "
            f"{r['ro_eager'] / r['ro_fused']:5.1f} | {r['tr_graph']:8.3f} {r['tr_fused']:8.3f} "
            f"{r['tr_graph'] / r['tr_fused']:5.1f} | {r['unfused']:8.3f} {r['fused']:8.3f} | "
            f"{r['state_MB_dense']:8.1f} {r['state_MB_rankk']:7.2f}",
            flush=True,
        )

    tag = f"rank{a.rank}_sw{a.sweeps}"
    json.dump(
        dict(args=vars(a), gpu=torch.cuda.get_device_name(), rows=rows),
        open(os.path.join(a.out, f"bench_{tag}.json"), "w"),
        indent=2,
    )
    keys = [
        "batch",
        "dense",
        "ro_eager",
        "ro_fused",
        "tr_graph",
        "tr_fused",
        "unfused",
        "fused",
        "state_MB_dense",
        "state_MB_rankk",
    ]
    with open(os.path.join(a.out, f"bench_{tag}.tsv"), "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write(
                "\t".join(f"{r[kk]:.4f}" if isinstance(r[kk], float) else str(r[kk]) for kk in keys) + "\n"
            )
    print(f"\n[saved] {a.out}/bench_{tag}.json, .tsv")
    print("unit: ms/token (24 layers). unfused = ro_eager + tr_graph, fused = ro_fused + tr_fused.")


if __name__ == "__main__":
    main()
