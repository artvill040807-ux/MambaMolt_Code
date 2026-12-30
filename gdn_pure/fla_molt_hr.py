"""fla_molt with per-head ranks from an HRC allocation."""

import json, torch
import fla_molt as FM

GL = FM.GL
HR = {"ranks": None, "cur": None}  # ranks: [L][H], cur: current GDN layer index (layer_idx order)
_orig_core = FM._core


def load_alloc(path_key):
    p, _, key = path_key.partition("#")
    d = json.load(open(p))
    a = d[key] if key else d[list(d)[0]]
    return [a[k] for k in sorted(a, key=int)]


def set_alloc(model, ranks):
    """ranks=None -> off (CFG rank 0 = dense). Layer order = GDN layers in layer_idx order"""
    L = sorted([m for m in model.modules() if isinstance(m, GL.GatedDeltaNet)], key=lambda m: m.layer_idx)
    for i, m in enumerate(L):
        if not hasattr(m, "_hr_hook"):
            m._hr_hook = m.register_forward_pre_hook(lambda mod, inp, i=i: HR.__setitem__("cur", i))
    if ranks is not None:
        assert len(ranks) == len(L), f"allocation has {len(ranks)} layers != GDN layers {len(L)}"
        assert all(len(r) == L[0].num_heads for r in ranks), "allocation head count mismatch"
    HR["ranks"] = ranks
    FM.CFG["rank"] = 0 if ranks is None else max(max(r) for r in ranks)


def _core_hr(q, k, v, g, beta, st, r):
    if HR["ranks"] is None or r <= 0:
        return _orig_core(q, k, v, g, beta, st, r)
    b, T, H, K = k.shape
    V = v.shape[-1]
    n = b * H
    rk = torch.tensor(HR["ranks"][HR["cur"]], device=q.device)
    assert rk.numel() == H and int(rk.max()) <= r
    keep = torch.arange(r, device=q.device)[None, :] < rk.repeat(b)[:, None]  # [n, r], row = b_i*H + h
    nt = lambda x: x.permute(0, 2, 1, *range(3, x.dim())).reshape(n, T, *x.shape[3:])
    qs, ks, vs, als, bes = nt(q), nt(k), nt(v), nt(g.exp()), nt(beta)
    o = torch.empty(n, T, V, device=q.device)
    t0 = 0
    if st is None:
        S0 = (bes[:, 0, None] * vs[:, 0])[:, :, None] * ks[:, 0, None, :]
        o[:, 0] = torch.einsum("nvk,nk->nv", S0, qs[:, 0])
        U, s, W = FM._handoff(S0, r)
        s = s * keep
        t0 = 1
    else:
        U, s, W = st["U"], st["s"], st["W"]
    for t in range(t0, T):
        ot, U, s, W = FM._step(
            U.float(), s.float(), W.float(), qs[:, t], ks[:, t], vs[:, t], als[:, t], bes[:, t]
        )
        o[:, t] = ot
        U, s, W = U.to(FM.FDT), (s * keep).to(FM.FDT), W.to(FM.FDT)
    return o.view(b, H, T, V).permute(0, 2, 1, 3), (U, s, W)


FM._core = _core_hr

if __name__ == "__main__":  # equivalence test: per-head rank (padding + mask) = uniform rank
    torch.manual_seed(0)
    b, T, H, K, V = 2, 96, 4, 256, 256
    q = FM._l2n(torch.randn(b, T, H, K, device="cuda")) * K**-0.5
    k = FM._l2n(torch.randn(b, T, H, K, device="cuda"))
    v = torch.randn(b, T, H, V, device="cuda")
    g = -torch.rand(b, T, H, device="cuda") * 0.1
    beta = torch.rand(b, T, H, device="cuda")
    rel = lambda x, y: ((x - y).norm() / y.norm()).item()
    HR["ranks"] = None
    o4, _ = FM._core(q, k, v, g, beta, None, 4)
    o8, _ = FM._core(q, k, v, g, beta, None, 8)
    HR["ranks"] = [[4, 4, 4, 8]]
    HR["cur"] = 0
    oh, _ = FM._core(q, k, v, g, beta, None, 8)
    HR["ranks"] = [[4, 4, 4, 4]]
    oa, _ = FM._core(q, k, v, g, beta, None, 8)
    print(
        f"[HRTEST] head 0-2 (rank 4, padded to kmax 8) vs uniform r4 : {rel(oh[:, :, :3], o4[:, :, :3]):.2e}  (expect < 1e-2)"
    )
    print(
        f"[HRTEST] head 3   (rank 8)                vs uniform r8 : {rel(oh[:, :, 3], o8[:, :, 3]):.2e}  (expect < 1e-2)"
    )
    print(f"[HRTEST] all rank 4 (kmax 8)               vs uniform r4 : {rel(oa, o4):.2e}  (expect < 1e-2)")

# RULER: per-head ranks also at the handoff
_orig_handoff = FM._handoff


def _handoff_hr(S, r):
    U, s, W = _orig_handoff(S, r)
    if HR["ranks"] is None or r <= 0:
        return U, s, W
    rk = torch.tensor(HR["ranks"][HR["cur"]], device=s.device)
    b = s.shape[0] // rk.numel()
    keep = torch.arange(r, device=s.device)[None, :] < rk.repeat(b)[:, None]
    return U, (s * keep).to(s.dtype), W


FM._handoff = _handoff_hr
