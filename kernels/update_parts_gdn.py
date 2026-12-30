"""State-update times of Qwen3.5 9B behind the estimated latency of "Online incr. SVD" in Table 4.

usage: update_parts_gdn.py dense|incr [BATCHES]
dense: vLLM's own decode kernel with an FP16 state, 24 layers in one CUDA graph (vLLM environment).
incr:  incremental SVD in PyTorch at rank 8 (HF environment). Preparing q, k, a and b is not timed, as in update_parts.py.
"""

import statistics, sys
import torch, torch.nn.functional as F

L, H, HK, P, N, K, dev = 24, 32, 16, 128, 128, 8, 'cuda'
torch.set_grad_enabled(False)


# ---------------------------------------------------------------- dense update


def dense_ms(B, sets=6, warmup=80, steps=60):
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode as decode,
    )

    g = torch.Generator(dev).manual_seed(0)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g)
    basis = rn(1, 1, HK, N, 40) / 40**0.5
    keys = lambda: ((basis @ rn(L, B, HK, 40, 1))[..., 0] + 0.2 * rn(L, B, HK, N)).reshape(L, B, -1)
    half = torch.bfloat16
    pool = []
    for _ in range(sets):
        q, k, v = keys(), keys(), rn(L, B, H * P)
        pool.append([torch.cat([q, k, v], 2).to(half), rn(L, B, H).to(half), rn(L, B, H).to(half)])
    now = [t.clone() for t in pool[0]]
    index = torch.arange(1, B + 1, device=dev, dtype=torch.int32)
    out = torch.empty(B, H * P, device=dev)
    dt_bias = rn(H) * 0.3
    a_log = rn(H) * 0.3 - 5
    state = [torch.zeros(B + 1, H, P, N, device=dev, dtype=torch.float16) for _ in range(L)]
    turn = 0

    def refresh():  # another input set, so a replay never sees the same token twice in a row
        nonlocal turn
        turn = (turn + 1) % sets
        for a, b in zip(now, pool[turn]):
            a.copy_(b, non_blocking=True)

    def step():
        for l in range(L):
            decode(
                mixed_qkv=now[0][l],
                a=now[1][l],
                b=now[2][l],
                A_log=a_log,
                dt_bias=dt_bias,
                scale=N**-0.5,
                initial_state=state[l],
                out=out.view(B, 1, H, P),
                ssm_state_indices=index,
                use_qk_l2norm_in_kernel=True,
            )

    refresh()
    step()
    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for _ in range(warmup):
        refresh()
        graph.replay()
    runs = []
    for _ in range(3):
        events = []
        for _ in range(steps):
            refresh()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            events.append((a, b))
        torch.cuda.synchronize()
        times = sorted(a.elapsed_time(b) for a, b in events)
        runs.append(times[len(times) // 2])
    assert torch.isfinite(out).all()
    return statistics.median(runs)


# ---------------------------------------------------------------- incremental SVD


def make_inputs(B, layers=L):  # q, k (unit length), v, a (decay), b (write gate) of each layer
    g = torch.Generator(dev).manual_seed(0)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g)
    n = B * H
    return [
        (
            F.normalize(rn(n, N), dim=-1) * N**-0.5,
            F.normalize(rn(n, N), dim=-1),
            rn(n, P),
            torch.sigmoid(rn(n) + 3),
            torch.sigmoid(rn(n) - 1),
        )
        for _ in range(layers)
    ]


def gram_schmidt(Q, x):
    c = torch.einsum('mpk,mp->mk', Q, x)
    r = x - torch.einsum('mpk,mk->mp', Q, c)
    rho = r.norm(dim=1)
    return c, rho, r / rho.clamp_min(1e-30)[:, None]


def incr_layer(U, S, V, q, k, v, a, b):  # S <- a S + b (v - a S k) k^T; read before truncation
    Uc, Vc = U.float().transpose(1, 2), V.float().transpose(1, 2)
    aS = a[:, None] * S.float()
    u = b[:, None] * (v - torch.einsum('mpk,mk->mp', Uc, aS * torch.einsum('mnk,mn->mk', Vc, k)))
    y = torch.einsum('mpk,mk->mp', Uc, aS * torch.einsum('mnk,mn->mk', Vc, q)) + u * (k * q).sum(
        -1, keepdim=True
    )
    a1, rho, eu = gram_schmidt(Uc, u)
    b1, xi, ev = gram_schmidt(Vc, k)
    C = torch.zeros(Uc.shape[0], K + 1, K + 1, device=dev)
    C[:, :K, :K] = torch.diag_embed(aS) + a1[:, :, None] * b1[:, None, :]
    C[:, :K, K] = a1 * xi[:, None]
    C[:, K, :K] = rho[:, None] * b1
    C[:, K, K] = rho * xi
    Uk, Sk, Vk = torch.linalg.svd(C)
    Un = torch.cat([Uc, eu[..., None]], -1) @ Uk[..., :K]
    Vn = torch.cat([Vc, ev[..., None]], -1) @ Vk.transpose(-1, -2)[..., :K]
    U.copy_(Un.transpose(1, 2))
    S.copy_(Sk[:, :K])
    V.copy_(Vn.transpose(1, 2))
    return y


def check():  # nothing is truncated during the first 8 tokens, so the output must equal the exact update
    n = 2 * H
    U, V = [torch.zeros(n, K, d, device=dev, dtype=torch.half) for d in (P, N)]
    S = torch.zeros(n, K, device=dev, dtype=torch.half)
    X = torch.zeros(n, P, N, device=dev, dtype=torch.float64)
    worst = 0.0
    for x in make_inputs(2, layers=K):
        y = incr_layer(U, S, V, *x)
        q, k, v, a, b = [t.double() for t in x]
        w = b[:, None] * (v - a[:, None] * torch.einsum('mpn,mn->mp', X, k))
        X = a[:, None, None] * X + w[..., None] * k[:, None]
        z = torch.einsum('mpn,mn->mp', X, q)
        worst = max(worst, ((y - z).norm() / z.norm()).item())
    print(f'[CHECK] output against the exact update, tokens 1-{K}: largest difference {worst:.1e}', flush=True)
    assert worst < 0.02


def incr_ms(B, warmup=3, steps=20):
    inputs = make_inputs(B)
    n = B * H
    unit = lambda d: [F.normalize(torch.randn(n, K, d, device=dev), dim=-1).half() for _ in range(L)]
    U, V = unit(P), unit(N)
    S = [(torch.rand(n, K, device=dev) * 5).half() for _ in range(L)]

    def step():
        for l in range(L):
            incr_layer(U[l], S[l], V[l], *inputs[l])

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    runs = []
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(steps):
            step()
        b.record()
        b.synchronize()
        runs.append(a.elapsed_time(b) / steps)
    assert all(torch.isfinite(t).all() for t in U + S + V)
    return statistics.median(runs)


if __name__ == '__main__':
    part = sys.argv[1]
    if part == 'incr':
        check()
    for B in [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else '1,64,256').split(',')]:
        ms = dense_ms(B) if part == 'dense' else incr_ms(B)
        print(f'[PART] {part} B={B} ms {ms:.3f} | {L} layers measured | {torch.cuda.get_device_name()}', flush=True)
        torch.cuda.empty_cache()
