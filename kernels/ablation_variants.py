"""PyTorch reference for the ablation rows: basis updated every T tokens, or fixed."""

import torch


def _diag(s):
    return torch.diag_embed(s)


def _readout(a, prev_c, u, b, c):
    # y = (a*h_prev + u b^T) c = a*(h_prev c) + u (b.c)
    return a[..., None] * prev_c + u * (b * c).sum(-1, keepdim=True)


class PeriodicLowRank:
    def __init__(self, k, period=1, store_dtype=None, renorm=False):
        self.k, self.period, self.t = k, period, 0
        self.renorm = renorm
        self.store_dtype = store_dtype  # e.g. torch.float16 to mimic fp16 storage
        self.U = self.M = self.V = None

    def _store(self, x):
        if self.store_dtype is None:
            return x
        return x.to(self.store_dtype).float()

    def init_from_dense(self, h):
        U, S, Vh = torch.linalg.svd(h.float(), full_matrices=False)
        k = self.k
        self.U = self._store(U[..., :k].contiguous())
        self.M = self._store(_diag(S[..., :k]))
        self.V = self._store(Vh[..., :k, :].transpose(-1, -2).contiguous())
        self.t = 0

    def step(self, a, u, b, c):
        U, M, V, k = self.U, self.M, self.V, self.k
        a, u, b, c = a.float(), u.float(), b.float(), c.float()
        a_ = a[..., None, None]
        prev_c = (U @ (M @ (V.transpose(-1, -2) @ c[..., None]))).squeeze(-1)
        y = _readout(a, prev_c, u, b, c)  # readout-first
        p = U.transpose(-1, -2) @ u[..., None]  # [Bt,H,k,1]
        q = V.transpose(-1, -2) @ b[..., None]  # [Bt,H,k,1]
        self.t += 1
        if self.t % self.period != 0:
            self.M = self._store(a_ * M + p @ q.transpose(-1, -2))
        else:
            ru = u[..., None] - U @ p
            rv = b[..., None] - V @ q
            nu = ru.norm(dim=-2, keepdim=True).clamp_min(1e-12)
            nv = rv.norm(dim=-2, keepdim=True).clamp_min(1e-12)
            Pn, Qn = ru / nu, rv / nv
            K = torch.zeros(*M.shape[:-2], k + 1, k + 1, device=M.device)
            K[..., :k, :k] = a_ * M + p @ q.transpose(-1, -2)
            K[..., :k, k:] = p * nv
            K[..., k:, :k] = nu * q.transpose(-1, -2)
            K[..., k:, k:] = nu * nv
            Uc, Sc, Vch = torch.linalg.svd(K)
            Un = torch.cat([U, Pn], -1) @ Uc[..., :k]
            Vn = torch.cat([V, Qn], -1) @ Vch.transpose(-1, -2)[..., :k]
            Sk = Sc[..., :k]
            if self.renorm:  # like K3: unit column length, length moved into the singular values
                cu = Un.norm(dim=-2, keepdim=True).clamp_min(1e-30)
                cv = Vn.norm(dim=-2, keepdim=True).clamp_min(1e-30)
                Un, Vn, Sk = Un / cu, Vn / cv, Sk * cu.squeeze(-2) * cv.squeeze(-2)
            self.U, self.V, self.M = self._store(Un), self._store(Vn), self._store(_diag(Sk))
        return y

    def dense(self):
        return self.U @ self.M @ self.V.transpose(-1, -2)


class FixedBasis:
    def __init__(self, Vfix, post=False):
        self.Vfix = Vfix.float()  # [H,N,r]
        self.Z = None
        self.post = post  # True: output from the state after truncation (projection)

    def init_from_dense(self, h):
        self.Z = h.float() @ self.Vfix

    def step(self, a, u, b, c):
        a, u, b, c = a.float(), u.float(), b.float(), c.float()
        prev_c = (self.Z @ (self.Vfix.transpose(-1, -2) @ c[..., None])).squeeze(-1)
        y = _readout(a, prev_c, u, b, c)  # readout-first
        bv = b[..., None, :] @ self.Vfix  # [Bt,H,1,r]
        self.Z = a[..., None, None] * self.Z + u[..., None] @ bv
        if self.post:
            y = (self.Z @ (self.Vfix.transpose(-1, -2) @ c[..., None])).squeeze(-1)
        return y

    def dense(self):
        return self.Z @ self.Vfix.transpose(-1, -2)


class GramCollector:
    """Accumulate G = sum h^T h per head from dense states, then top-r eigenvectors."""

    def __init__(self):
        self.G = None

    def add(self, h):  # h [Bt,H,P,N]
        g = (h.float().transpose(-1, -2) @ h.float()).sum(0)  # [H,N,N]
        self.G = g if self.G is None else self.G + g

    def basis(self, r):
        evals, evecs = torch.linalg.eigh(self.G)  # ascending
        return evecs[..., -r:].flip(-1).contiguous()  # [H,N,r]


def matched_fixed_rank(k, P, N):
    return max(1, round(k * (P + N + 1) / P))


def _selftest():
    torch.manual_seed(0)
    Bt, H, P, N, k, T = 2, 3, 16, 32, 4, 64
    gen = lambda *s: torch.randn(*s)
    h0 = gen(Bt, H, P, 2) @ gen(Bt, H, 2, N)
    a = torch.rand(T, Bt, H) * 0.2 + 0.8
    u, b, c = gen(T, Bt, H, P), gen(T, Bt, H, N), gen(T, Bt, H, N)
    outer = lambda t: u[t][..., :, None] @ b[t][..., None, :]

    # 1) period 1 == best rank-k of (a * previous + u b^T) at every step
    m = PeriodicLowRank(k, 1)
    m.init_from_dense(h0)
    worst = 0.0
    for t in range(T):
        prev = m.dense()
        m.step(a[t], u[t], b[t], c[t])
        target = a[t][..., None, None] * prev + outer(t)
        Ut, St, Vt = torch.linalg.svd(target)
        best = Ut[..., :k] @ _diag(St[..., :k]) @ Vt[..., :k, :]
        worst = max(worst, ((m.dense() - best).norm() / best.norm()).item())
    print(f"[1] period=1 vs exact best rank-{k} (max rel err): {worst:.2e}  (expect < 1e-4)")

    # 2) FixedBasis with full rank N == dense recurrence
    fb = FixedBasis(torch.eye(N).expand(H, N, N))
    fb.init_from_dense(h0)
    h = h0.clone()
    err = 0.0
    for t in range(T):
        h = a[t][..., None, None] * h + outer(t)
        y_ref = (h @ c[t][..., None]).squeeze(-1)
        y = fb.step(a[t], u[t], b[t], c[t])
        err = max(err, ((y - y_ref).norm() / y_ref.norm()).item())
    print(f"[2] FixedBasis(r=N) vs dense (max rel err): {err:.2e}  (expect < 1e-5)")

    # 3) period 16: basis only changes on refresh steps
    m = PeriodicLowRank(k, 16)
    m.init_from_dense(h0)
    changed = []
    for t in range(T):
        U_before = m.U.clone()
        m.step(a[t], u[t], b[t], c[t])
        changed.append(not torch.allclose(U_before, m.U))
    steps = [i + 1 for i, ch in enumerate(changed) if ch]
    print(f"[3] period=16 basis changed at steps: {steps}  (expect [16, 32, 48, 64])")

    # 4) matched rank example
    print(f"[4] matched fixed-basis rank for k=4, P=64, N=128: {matched_fixed_rank(4, 64, 128)}")

    # 5) readout-first: y == (a * stored_prev + u b^T) c exactly, for every variant
    Vfix = torch.linalg.qr(gen(H, N, 8))[0]
    worst = 0.0
    for mk in (lambda: PeriodicLowRank(k, 1), lambda: PeriodicLowRank(k, 16), lambda: FixedBasis(Vfix)):
        m = mk()
        m.init_from_dense(h0)
        for t in range(T):
            prev = m.dense()
            y = m.step(a[t], u[t], b[t], c[t])
            y_ref = ((a[t][..., None, None] * prev + outer(t)) @ c[t][..., None]).squeeze(-1)
            worst = max(worst, ((y - y_ref).norm() / y_ref.norm()).item())
    print(f"[5] readout-first, all variants (max rel err): {worst:.2e}  (expect < 1e-5)")


if __name__ == "__main__":
    _selftest()
