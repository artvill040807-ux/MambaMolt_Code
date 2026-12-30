"""State-update times of Nemotron Nano 9B v2 behind the estimated latencies in Table 4 (Qwen3.5: update_parts_gdn.py)."""

import statistics, sys, time, torch, torch.nn.functional as F

WHAT, BS = sys.argv[1].split(','), [int(b) for b in sys.argv[2].split(',')]
NL = 27
LS = int(sys.argv[3]) if len(sys.argv) > 3 else NL
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
H, P, N, G, K, dev = 128, 80, 128, 8, 4, 'cuda'


def make_inputs(B):
    n = B * H
    g = torch.Generator(device=dev).manual_seed(0)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g)
    return dict(
        P=[(rn(n, P) * 0.3).contiguous() for _ in range(LS)],
        Q=[(rn(n, N) * 0.5).contiguous() for _ in range(LS)],
        C=[(rn(n, N) * 0.5).contiguous() for _ in range(LS)],
        D=[(0.5 + 0.5 * torch.rand(n, device=dev, generator=g)).contiguous() for _ in range(LS)],
    )


def factors(n):
    mk = lambda d: [F.normalize(torch.randn(n, K, d, device=dev), dim=-1).half() for _ in range(LS)]
    return mk(P), [(torch.rand(n, K, device=dev) * 5).half() for _ in range(LS)], mk(N)


def dense_fn(B):
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update as sssu

    st = torch.randn(LS, B, H, P, N, device=dev, dtype=torch.half).mul_(0.01)
    x = torch.randn(LS, B, H, P, device=dev).half()
    dt = (0.01 + 0.09 * torch.rand(LS, B, H, device=dev)).half()
    A = -(0.5 + 8.0 * torch.rand(LS, H, device=dev))
    D = torch.randn(LS, H, device=dev)
    Bg = (0.5 * torch.randn(LS, B, G, N, device=dev)).half()
    Cg = (0.5 * torch.randn(LS, B, G, N, device=dev)).half()
    db = torch.zeros(H, device=dev)[:, None].expand(H, P)

    def f():
        for l in range(LS):
            sssu(
                st[l],
                x[l],
                dt[l][:, :, None].expand(B, H, P),
                A[l][:, None, None].expand(H, P, N),
                Bg[l],
                Cg[l],
                D=D[l][:, None].expand(H, P),
                dt_bias=db,
            )

    return f


def full_fn(B, inp):
    U, S, V = factors(B * H)

    def f():
        for l in range(LS):
            p, q, c, d = inp['P'][l], inp['Q'][l], inp['C'][l], inp['D'][l]
            X = torch.einsum('mkp,mk,mkn->mpn', U[l].float(), S[l].float(), V[l].float())
            X = d[:, None, None] * X + p[:, :, None] * q[:, None, :]
            y = torch.einsum('mpn,mn->mp', X, c)
            Uf, sf, Vh = torch.linalg.svd(X, full_matrices=False)
            U[l].copy_(Uf[..., :K].transpose(1, 2))
            S[l].copy_(sf[:, :K])
            V[l].copy_(Vh[:, :K, :])

    return f


def incr_fn(B, inp):
    U, S, V = factors(B * H)

    def gs(Q, x):
        al = torch.einsum('mpk,mp->mk', Q, x)
        r = x - torch.einsum('mpk,mk->mp', Q, al)
        rho = r.norm(dim=1)
        return al, rho, r / rho.clamp_min(1e-30)[:, None]

    def f():
        for l in range(LS):
            p, q, c, d = inp['P'][l], inp['Q'][l], inp['C'][l], inp['D'][l]
            Uc, Vc, Sf = U[l].float().transpose(1, 2), V[l].float().transpose(1, 2), S[l].float()
            y = torch.einsum('mpk,mk->mp', Uc, d[:, None] * Sf * torch.einsum('mnk,mn->mk', Vc, c)) + p * (
                q * c
            ).sum(-1, keepdim=True)
            a1, rho, eu = gs(Uc, p)
            b1, xi, ev = gs(Vc, q)
            C = torch.zeros(Uc.shape[0], K + 1, K + 1, device=dev)
            C[:, :K, :K] = torch.diag_embed(d[:, None] * Sf) + a1[:, :, None] * b1[:, None, :]
            C[:, :K, K] = a1 * xi[:, None]
            C[:, K, :K] = rho[:, None] * b1
            C[:, K, K] = rho * xi
            Uk, Sk, Vk = torch.linalg.svd(C)
            Un = torch.cat([Uc, eu[..., None]], -1) @ Uk[..., :K]
            Vn = torch.cat([Vc, ev[..., None]], -1) @ Vk.transpose(-1, -2)[..., :K]
            U[l].copy_(Un.transpose(1, 2))
            S[l].copy_(Sk[:, :K])
            V[l].copy_(Vn.transpose(1, 2))

    return f


def graphed(f):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        [f() for _ in range(3)]
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    torch.cuda.synchronize()
    return g.replay


def events(f, warm, it, reps):
    [f() for _ in range(warm)]
    torch.cuda.synchronize()
    v = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        [f() for _ in range(it)]
        e.record()
        e.synchronize()
        v.append(s.elapsed_time(e) / it)
    return statistics.median(v)


def wall(f, reps):
    f()
    torch.cuda.synchronize()
    v = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        v.append(1e3 * (time.perf_counter() - t))
    return statistics.median(v)


for B in BS:
    inp = make_inputs(B)
    for w in WHAT:
        t = (
            events(graphed(dense_fn(B)), 10, 50, 5)
            if w == 'dense'
            else events(incr_fn(B, inp), 3, 20, 3) if w == 'incr' else wall(full_fn(B, inp), REPS)
        )
        print(
            f'[PART] {w} B={B} ms {t * NL / LS:.3f} | {LS} layers measured | {torch.cuda.get_device_name()}',
            flush=True,
        )
        torch.cuda.empty_cache()
    del inp
    torch.cuda.empty_cache()
