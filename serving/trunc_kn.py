"""Jacobi SVD of the core matrix for any rank."""

import torch
import cupy as cp
from trunc_k123 import KSRC, _cp_stream  # noqa: F401  (_cp_stream re-exported)


class TruncKn:
    def __init__(self, M, k=8, sweeps=6, verbose=True, **_):
        n = k + 1
        self.M, self.k = M, k
        self.W = torch.empty(n * n, M, device="cuda", dtype=torch.float32)
        self.Uc = torch.empty_like(self.W)
        self.R = torch.empty_like(self.W)
        self.Sv = torch.empty(n, M, device="cuda", dtype=torch.float32)
        name = f"jacobi_tpm<{n},{sweeps}>"
        self.fn = cp.RawModule(code=KSRC, options=("-std=c++14",), name_expressions=[name]).get_function(name)
        if verbose:
            print(
                f"[K2] {name} regs/thread={self.fn.num_regs} local(spill) bytes/thread={self.fn.local_size_bytes}",
                flush=True,
            )
        self._cw, self._cu, self._cr, self._cs = (cp.asarray(t) for t in (self.W, self.Uc, self.R, self.Sv))
