"""Falls back to eigh when the SVD of the prefill state does not converge."""

import torch
import granite_common as GC

_N = [0]


def _svd_safe(M):
    try:
        return torch.linalg.svd(M, full_matrices=False)
    except Exception:
        sh = M.shape
        flat = torch.nan_to_num(M.reshape(-1, sh[-2], sh[-1]), nan=0.0, posinf=0.0, neginf=0.0)
        Us, Ss, Vs = [], [], []
        for x in flat:
            try:
                u, s, vh = torch.linalg.svd(x, full_matrices=False)
            except Exception:
                _N[0] += 1
                w, Q = torch.linalg.eigh(x @ x.T)
                w, Q = w.flip(-1).clamp_min(0), Q.flip(-1)
                s = w.sqrt()
                r = min(sh[-2], sh[-1])
                u, s = Q[:, :r], s[:r]
                vh = torch.where(
                    s[:, None] > 1e-30, (u.T @ x) / s[:, None].clamp_min(1e-30), torch.zeros_like(u.T @ x)
                )
            Us.append(u)
            Ss.append(s)
            Vs.append(vh)
        if _N[0]:
            print(
                f"[HANDOFF-SAFE] SVD convergence failures so far: {_N[0]} matrices -> eigh fallback",
                flush=True,
            )
        return (
            torch.stack(Us).reshape(*sh[:-2], *Us[0].shape),
            torch.stack(Ss).reshape(*sh[:-2], -1),
            torch.stack(Vs).reshape(*sh[:-2], *Vs[0].shape),
        )


def handoff(state, k):
    b, h = state.shape[:2]
    if state.shape[-2] < GC.PE:
        state = torch.nn.functional.pad(state, (0, 0, 0, GC.PE - state.shape[-2]))
    U, S, Vh = _svd_safe(state.detach().double().cpu())
    return (
        U[..., :k].transpose(-1, -2).reshape(b * h, k, GC.PE).to(GC.dev, GC.FDT),
        S[..., :k].reshape(b * h, k).to(GC.dev, GC.SDT),
        Vh[..., :k, :].reshape(b * h, k, GC.N).to(GC.dev, GC.FDT),
    )


GC.handoff = handoff
