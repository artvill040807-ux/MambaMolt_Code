"""Handoff kernel when P is not a power of two (Nano, P = 80): rows in two parts, 64 + 16."""

import triton
import triton.language as tl


@triton.jit
def _mgs2(Ya, Yb, ci, L: tl.constexpr):
    for j in tl.static_range(L):
        sel = ci[None, :] == j
        ca = tl.sum(tl.where(sel, Ya, 0.0), axis=1)
        cb = tl.sum(tl.where(sel, Yb, 0.0), axis=1)
        nrm = tl.sqrt(tl.sum(ca * ca, axis=0) + tl.sum(cb * cb, axis=0))
        inv = tl.where(nrm > 1e-30, 1.0 / tl.maximum(nrm, 1e-30), 0.0)
        ca = ca * inv
        cb = cb * inv
        d = tl.sum(Ya * ca[:, None], axis=0) + tl.sum(Yb * cb[:, None], axis=0)
        Ya = tl.where(sel, ca[:, None], Ya - tl.where(ci[None, :] > j, ca[:, None] * d[None, :], 0.0))
        Yb = tl.where(sel, cb[:, None], Yb - tl.where(ci[None, :] > j, cb[:, None] * d[None, :], 0.0))
    return Ya, Yb


@triton.jit
def _range_kernel_split(
    X, OM, Q, T, P0, PA: tl.constexpr, PB: tl.constexpr, N: tl.constexpr, L: tl.constexpr, ITERS: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    pa = tl.arange(0, PA)
    pb = tl.arange(0, PB)
    nn = tl.arange(0, N)
    ll = tl.arange(0, L)
    base = X + pid * (P0 * N)
    xa = tl.load(base + pa[:, None] * N + nn[None, :])
    bm = (PA + pb) < P0
    xb = tl.load(base + (PA + pb[:, None]) * N + nn[None, :], mask=bm[:, None], other=0.0)
    s = tl.sqrt(tl.sum(tl.sum(xa * xa, axis=1), axis=0) + tl.sum(tl.sum(xb * xb, axis=1), axis=0))
    inv = tl.where(s > 1e-30, 1.0 / tl.maximum(s, 1e-30), 0.0)
    xa = xa * inv
    xb = xb * inv
    om = tl.load(OM + nn[:, None] * L + ll[None, :])
    ya = tl.dot(xa, om, input_precision="ieee")
    yb = tl.dot(xb, om, input_precision="ieee")
    gaa = tl.dot(xa, tl.trans(xa), input_precision="ieee")
    gab = tl.dot(xa, tl.trans(xb), input_precision="ieee")
    gbb = tl.dot(xb, tl.trans(xb), input_precision="ieee")
    gba = tl.trans(gab)
    for _ in tl.static_range(ITERS):
        qa, qb = _mgs2(ya, yb, ll, L)
        qa, qb = _mgs2(qa, qb, ll, L)
        ya = tl.dot(gaa, qa, input_precision="ieee") + tl.dot(gab, qb, input_precision="ieee")
        yb = tl.dot(gba, qa, input_precision="ieee") + tl.dot(gbb, qb, input_precision="ieee")
    qa, qb = _mgs2(ya, yb, ll, L)
    qa, qb = _mgs2(qa, qb, ll, L)
    ga = tl.dot(gaa, qa, input_precision="ieee") + tl.dot(gab, qb, input_precision="ieee")
    gb = tl.dot(gba, qa, input_precision="ieee") + tl.dot(gbb, qb, input_precision="ieee")
    t = tl.dot(tl.trans(qa), ga, input_precision="ieee") + tl.dot(tl.trans(qb), gb, input_precision="ieee")
    PQ: tl.constexpr = PA + PB
    tl.store(Q + pid * (PQ * L) + pa[:, None] * L + ll[None, :], qa)
    tl.store(Q + pid * (PQ * L) + (PA + pb[:, None]) * L + ll[None, :], qb)
    tl.store(T + pid * (L * L) + ll[:, None] * L + ll[None, :], t)


def split_sizes(P0):
    PA = 1 << (P0.bit_length() - 1)
    PB = max(16, triton.next_power_of_2(P0 - PA))
    return PA, PB


import torch

_OM = {}


def topk_svd_split(X, k, oversample, iters, seed, warps=4, eigh_chunk=4096):
    """same output as fast_handoff2.topk_svd (PA+PB split kernel when P is not a power of two)"""
    shp = X.shape[:-2]
    P0, N = X.shape[-2:]
    X = X.reshape(-1, P0, N).float().contiguous()
    M = X.shape[0]
    L = k + oversample
    PA, PB = split_sizes(P0)
    key = (X.device, N, L, seed)
    if key not in _OM:
        g = torch.Generator(device=X.device).manual_seed(seed)
        _OM[key] = torch.randn(N, L, device=X.device, generator=g).contiguous()
    Q = torch.empty(M, PA + PB, L, device=X.device, dtype=torch.float32)
    T = torch.empty(M, L, L, device=X.device, dtype=torch.float32)
    if M > 0:
        _range_kernel_split[(M,)](X, _OM[key], Q, T, P0, PA=PA, PB=PB, N=N, L=L, ITERS=iters, num_warps=warps)
    T = 0.5 * (T + T.transpose(-1, -2))
    Wv = (
        torch.cat([torch.linalg.eigh(T[i : i + eigh_chunk])[1] for i in range(0, M, eigh_chunk)])
        if M > 0
        else T
    )
    Wv = Wv[..., -k:].flip(-1)
    U = (Q @ Wv).transpose(-1, -2)[..., :P0].contiguous()
    Z = U @ X
    S = torch.linalg.vector_norm(Z, dim=-1)
    V = Z / S.clamp(min=1e-30)[..., None]
    return U.reshape(*shp, k, P0), S.reshape(*shp, k), V.reshape(*shp, k, N)
