"""Batched randomized SVD that turns the prefill state into rank-k factors."""

import torch


def _orth(Y):
    """Cholesky-QR, twice (CholQR2), in fp64 (tiny l x l Gram). Y [M,P,l] -> Q [M,P,l] fp32."""
    Y = Y.double()
    l = Y.shape[-1]
    eye = torch.eye(l, device=Y.device, dtype=Y.dtype)
    for _ in range(2):
        G = Y.transpose(-1, -2) @ Y
        tr = G.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-300)
        G = G + (1e-12 * tr / l)[:, None, None] * eye
        R, _ = torch.linalg.cholesky_ex(G, upper=True)
        Y = torch.linalg.solve_triangular(R, Y, upper=True, left=False)
    return Y.float()


def topk_svd(X, k=8, oversample=8, iters=4, seed=0):
    """X [..., P, N] -> U [..., k, P], S [..., k], V [..., k, N]"""
    shp = X.shape[:-2]
    P, N = X.shape[-2:]
    X = X.reshape(-1, P, N).float()
    M = X.shape[0]
    l = min(k + oversample, P)
    g = torch.Generator(device=X.device).manual_seed(seed)
    Om = torch.randn(N, l, device=X.device, generator=g)
    Y = X @ Om  # [M,P,l] range of X
    Gm = X @ X.transpose(-1, -2)  # [M,P,P] Gram
    for _ in range(iters):
        Y = Gm @ _orth(Y)
    Q = _orth(Y)  # [M,P,l]
    T = Q.transpose(-1, -2) @ Gm @ Q  # [M,l,l]
    T = 0.5 * (T + T.transpose(-1, -2))
    T = T / T.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-30)[:, None, None]
    Td = T.double()  # tiny l x l, fp64 for robustness
    Wv = torch.cat([torch.linalg.eigh(Td[i : i + 4096])[1] for i in range(0, M, 4096)]).float()  # ascending;
    # chunked: cusolver XsyevBatched rejects very large batches (32768 failed)
    Wv = Wv[..., -k:].flip(-1)  # top-k, descending
    U = (Q @ Wv).transpose(-1, -2)  # [M,k,P]
    Z = U @ X  # [M,k,N], rows orthogonal, norms = singular values
    S = torch.linalg.vector_norm(Z, dim=-1)  # [M,k]
    V = Z / S.clamp(min=1e-30)[..., None]
    return U.reshape(*shp, k, P), S.reshape(*shp, k), V.reshape(*shp, k, N)
