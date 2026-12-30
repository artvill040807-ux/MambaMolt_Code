"""FP32 version of fast_handoff.py; falls back to FP64 when eigh does not converge."""

import os
import torch
import triton
import triton.language as tl
from ho_split import topk_svd_split

HO_SPLIT = (
    os.environ.get("MOLT_HO_SPLIT", "1") == "1"
)  # P that is not a power of two (80) uses the split 64+16 kernel
from ho_split import _range_kernel_split, split_sizes

HO_SPLIT = (
    os.environ.get("MOLT_HO_SPLIT", "1") == "1"
)  # P that is not a power of two (80) uses the split 64+16 kernel


@triton.jit
def _mgs(Y, ci, L: tl.constexpr):
    """modified Gram-Schmidt on the L columns of Y [P, L] (fp32); zero columns stay zero."""
    for j in tl.static_range(L):
        sel = ci[None, :] == j
        col = tl.sum(tl.where(sel, Y, 0.0), axis=1)
        nrm = tl.sqrt(tl.sum(col * col, axis=0))
        col = col * tl.where(nrm > 1e-30, 1.0 / tl.maximum(nrm, 1e-30), 0.0)
        d = tl.sum(Y * col[:, None], axis=0)
        Y = tl.where(sel, col[:, None], Y - tl.where(ci[None, :] > j, col[:, None] * d[None, :], 0.0))
    return Y


@triton.jit
def _range_kernel(X, OM, Q, T, P0, P: tl.constexpr, N: tl.constexpr, L: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    pp = tl.arange(0, P)
    nn = tl.arange(0, N)
    ll = tl.arange(0, L)
    x = tl.load(X + pid * (P0 * N) + pp[:, None] * N + nn[None, :], mask=pp[:, None] < P0, other=0.0)
    s = tl.sqrt(tl.sum(tl.sum(x * x, axis=1), axis=0))
    x = x * tl.where(s > 1e-30, 1.0 / tl.maximum(s, 1e-30), 0.0)  # trace(G) = 1 -> no fp32 range issues
    om = tl.load(OM + nn[:, None] * L + ll[None, :])
    y = tl.dot(x, om, input_precision="ieee")  # [P, L] range sketch
    g = tl.dot(x, tl.trans(x), input_precision="ieee")  # [P, P] Gram
    for _ in tl.static_range(ITERS):
        q = _mgs(_mgs(y, ll, L), ll, L)
        y = tl.dot(g, q, input_precision="ieee")
    q = _mgs(_mgs(y, ll, L), ll, L)
    gq = tl.dot(g, q, input_precision="ieee")
    t = tl.dot(tl.trans(q), gq, input_precision="ieee")  # [L, L] Rayleigh-Ritz
    tl.store(Q + pid * (P * L) + pp[:, None] * L + ll[None, :], q)
    tl.store(T + pid * (L * L) + ll[:, None] * L + ll[None, :], t)


_OM = {}
ITERS = int(os.environ.get("MOLT_HANDOFF_ITERS", "2"))
EIGH_CHUNK = int(os.environ.get("MOLT_EIGH_CHUNK", "4096"))
WARPS = int(os.environ.get("MOLT_HANDOFF_WARPS", "4"))


_EIGH_FALLBACK = [0, 0]  # [FP64 retries, jitter retries]


def _eigh_safe(T):
    """Eigenvectors of T; retries in FP64, then with a small jitter, when eigh does not converge"""
    try:
        return torch.linalg.eigh(T)[1]
    except torch.linalg.LinAlgError:
        Td = T.double()
        if not torch.isfinite(Td).all():
            raise RuntimeError(
                f"[EIGH] T has {int((~torch.isfinite(Td)).sum())} nan/inf entries: bad input state"
            )
        try:
            _EIGH_FALLBACK[0] += 1
            return torch.linalg.eigh(Td)[1].float()
        except torch.linalg.LinAlgError:
            _EIGH_FALLBACK[1] += 1
            n = Td.shape[-1]
            eps = Td.diagonal(dim1=-2, dim2=-1).abs().mean(-1).clamp_min(1e-30)[..., None, None] * 1e-10
            return torch.linalg.eigh(Td + eps * torch.eye(n, device=Td.device, dtype=Td.dtype))[1].float()


import atexit

atexit.register(
    lambda: print(f"[EIGH] fallback FP64 {_EIGH_FALLBACK[0]}, jitter {_EIGH_FALLBACK[1]}", flush=True)
)


def topk_svd(X, k=8, oversample=8, iters=None, seed=0):
    if HO_SPLIT and X.shape[-2] & (X.shape[-2] - 1):
        return topk_svd_split(X, k, oversample, ITERS if iters is None else iters, seed, WARPS, EIGH_CHUNK)
    """X [..., P, N] -> U [..., k, P], S [..., k], V [..., k, N] (rows orthonormal, S descending). fp32 only."""
    iters = ITERS if iters is None else iters
    shp = X.shape[:-2]
    P, N = X.shape[-2:]
    X = X.reshape(-1, P, N).float().contiguous()
    M = X.shape[0]
    P0 = P  # no padded copy: the kernel masks rows after P0
    P = triton.next_power_of_2(P)
    L = k + oversample
    assert L & (L - 1) == 0 and P & (P - 1) == 0 and N & (N - 1) == 0 and L <= P
    key = (X.device, N, L, seed)
    if key not in _OM:
        g = torch.Generator(device=X.device).manual_seed(seed)
        _OM[key] = torch.randn(N, L, device=X.device, generator=g).contiguous()
    T = torch.empty(M, L, L, device=X.device, dtype=torch.float32)
    if HO_SPLIT and P0 != P:
        PA, PB = split_sizes(P0)
        Q = torch.empty(M, PA + PB, L, device=X.device, dtype=torch.float32)
        if M > 0:
            _range_kernel_split[(M,)](
                X, _OM[key], Q, T, P0, PA=PA, PB=PB, N=N, L=L, ITERS=iters, num_warps=WARPS
            )
    else:
        Q = torch.empty(M, P, L, device=X.device, dtype=torch.float32)
        if M > 0:
            _range_kernel[(M,)](X, _OM[key], Q, T, P0, P=P, N=N, L=L, ITERS=iters, num_warps=WARPS)
    T = 0.5 * (T + T.transpose(-1, -2))
    if __import__("os").environ.get("HO_DEBUG"):
        _bad = ~torch.isfinite(T).flatten(1).all(1)
        if _bad.any():
            _xa = X.abs().flatten(1).amax(1)
            _xf = torch.isfinite(X).flatten(1).all(1)
            _qf = torch.isfinite(Q).flatten(1).all(1)
            _ok = torch.isfinite(_xa)
            print(
                f"[HODBG] k={k} L={L} P={P0} N={N} M={M} iters={iters} | non-finite T {int(_bad.sum())}/{M} | of these X finite {int(_xf[_bad].sum())}/{int(_bad.sum())} "
                f"| X absmax: bad {_xa[_bad].max().item():.3e}, good max {_xa[_ok & ~_bad].max().item() if (_ok & ~_bad).any() else float('nan'):.3e}, "
                f"good median {_xa[_ok & ~_bad].median().item() if (_ok & ~_bad).any() else float('nan'):.3e} | of these Q finite {int(_qf[_bad].sum())} "
                f"| idx {_bad.nonzero().flatten()[:8].tolist()}",
                flush=True,
            )
            torch.save(
                {"X": X[_bad][:4].cpu(), "k": k, "L": L, "iters": iters},
                __import__("os").path.abspath("hodbg_X.pt"),
            )
    Wv = torch.cat([_eigh_safe(T[i : i + EIGH_CHUNK]) for i in range(0, M, EIGH_CHUNK)]) if M > 0 else T
    Wv = Wv[..., -k:].flip(-1)  # top-k, descending
    U = (Q @ Wv).transpose(-1, -2)[..., :P0].contiguous()  # [M,k,P0]
    P = P0
    Z = U @ X  # [M,k,N]
    S = torch.linalg.vector_norm(Z, dim=-1)
    V = Z / S.clamp(min=1e-30)[..., None]
    return U.reshape(*shp, k, P), S.reshape(*shp, k), V.reshape(*shp, k, N)
