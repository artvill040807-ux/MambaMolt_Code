"""torch.linalg.eigh in chunks: cuSOLVER fails on very large batches."""

import torch

_eigh = torch.linalg.eigh
LIMIT = 1 << 30
MAXB = 1 << 14  # max matrices per call


def eigh(A, UPLO="L", *, out=None):
    if out is not None or A.dim() < 3:
        return _eigh(A, UPLO=UPLO) if out is None else _eigh(A, UPLO=UPLO, out=out)
    n = A.shape[-1]
    flat = A.reshape(-1, n, n)
    if not torch.isfinite(flat).all():
        print(
            f"[eigh warning] NaN/inf matrices {int((~torch.isfinite(flat)).flatten(1).any(1).sum())} / {flat.shape[0]}",
            flush=True,
        )
    if A.numel() <= LIMIT and flat.shape[0] <= MAXB:
        return _eigh(A, UPLO=UPLO)
    step = max(1, min(LIMIT // (n * n), MAXB))

    def one(X):
        try:
            return _eigh(X, UPLO=UPLO)
        except RuntimeError:
            print(f"[eigh] cusolver failed -> CPU ({X.shape[0]} matrices)", flush=True)
            l, v = _eigh(X.cpu(), UPLO=UPLO)
            return l.to(X.device), v.to(X.device)

    parts = [one(flat[i : i + step]) for i in range(0, flat.shape[0], step)]
    L = torch.cat([p[0] for p in parts]).reshape(*A.shape[:-1])
    V = torch.cat([p[1] for p in parts]).reshape(A.shape)
    return torch.return_types.linalg_eigh((L, V))


torch.linalg.eigh = eigh
