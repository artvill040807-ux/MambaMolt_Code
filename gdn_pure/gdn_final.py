"""Final method for the pure GDN model: FP32 Sigma, stochastic rounding of U and V, RWT.

usage: GDN_FIN=1 [GDN_METRIC=metric.pt] python gdn_final.py SCRIPT.py [arguments]
"""

import atexit, os, runpy, sys, torch, torch.nn.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fla_molt as FM, fla_molt_hr as HRM

ON = os.environ.get('GDN_FIN', '1') == '1'
MP = os.environ.get('GDN_METRIC', '')
SEED = int(os.environ.get('MOLT_SR_SEED', '0'))
MET = None
GEN = [None]
ST = {'bad': 0, 'u': 0, 'v': 0, 'n': 0}
e = torch.einsum


def met(b):
    global MET
    if not MP:
        return None, None
    if MET is None:
        d = torch.load(MP, map_location='cuda')
        MET = (d['F'].float(), d['Fi'].float())
    l = HRM.HR['cur']
    return MET[0][l].repeat(b, 1, 1), MET[1][l].repeat(b, 1, 1)


def sr(x):  # one of the two FP16 neighbors, with probability proportional to the distance
    if GEN[0] is None:
        GEN[0] = torch.Generator('cuda').manual_seed(SEED)
    m = x.abs().float()
    h = m.half()
    i = h.view(torch.int16)
    lo = torch.where(h.float() > m, i - 1, i)
    a = lo.view(torch.float16).float()
    b = (lo + 1).view(torch.float16).float()
    up = torch.rand(x.shape, device=x.device, generator=GEN[0]) * (b - a) < (m - a)
    y = torch.where(up, lo + 1, lo).view(torch.float16)
    return torch.where(x < 0, -y, y)


def keepmask(n, r):
    rk = torch.tensor(HRM.HR['ranks'][HRM.HR['cur']], device='cuda')
    assert int(rk.max()) <= r
    return torch.arange(r, device='cuda')[None] < rk.repeat(n // rk.numel())[:, None]


def zr(U, s, W, keep):  # drop directions beyond the head's rank or below 2^-19 of the largest singular value
    s = s * keep
    z = s > 2**-19 * s.amax(1, keepdim=True)
    return U * z[..., None], s * z, W * z[..., None]


def handoff(S, r):
    if not ON or HRM.HR['ranks'] is None or r <= 0:
        return H0(S, r)
    S = S.reshape(-1, S.shape[-2], S.shape[-1]).float()
    F_, _ = met(S.shape[0] // len(HRM.HR['ranks'][0]))
    X = S if F_ is None else S @ F_
    U, s, W = torch.linalg.svd(X, full_matrices=False)
    U, s, W = zr(U[..., :r].mT, s[:, :r], W[:, :r], keepmask(S.shape[0], r))
    return sr(U.contiguous()), s.contiguous(), sr(W.contiguous())


def step(
    U, s, W, qf, kf, vf, a1, b1, F_, Fi
):  # same order as fla_molt._step; only the read and write coordinates differ
    qr, kr, kw = (
        (qf, kf, kf)
        if F_ is None
        else (e('nkj,nj->nk', Fi, qf), e('nkj,nj->nk', Fi, kf), e('nkj,nj->nk', F_, kf))
    )
    Sk = e('nrv,nr->nv', U, s * e('nrk,nk->nr', W, kr))
    u = b1[:, None] * (vf - a1[:, None] * Sk)
    o = a1[:, None] * e('nrv,nr->nv', U, s * e('nrk,nk->nr', W, qr)) + u * (kf * qf).sum(-1, keepdim=True)
    ap = e('nrv,nv->nr', U, u)
    rp = u - e('nr,nrv->nv', ap, U)
    aq = e('nrk,nk->nr', W, kw)
    rq = kw - e('nr,nrk->nk', aq, W)
    a2 = e('nrv,nv->nr', U, rp)
    rp = rp - e('nr,nrv->nv', a2, U)
    ap = ap + a2
    b2 = e('nrk,nk->nr', W, rq)
    rq = rq - e('nr,nrk->nk', b2, W)
    aq = aq + b2
    bp = rp.norm(dim=-1)
    ep = rp / bp.clamp_min(1e-30)[:, None]
    bq = rq.norm(dim=-1)
    eq = rq / bq.clamp_min(1e-30)[:, None]
    kp = bp > FM.GSTOL * u.norm(dim=-1)
    kq = bq > FM.GSTOL * kw.norm(dim=-1)
    bp = bp * kp
    ep = ep * kp[:, None]
    bq = bq * kq
    eq = eq * kq[:, None]
    A = torch.cat([ap, bp[:, None]], 1)
    B = torch.cat([aq, bq[:, None]], 1)
    C = torch.diag_embed(TF.pad(a1[:, None] * s, (0, 1))) + A[:, :, None] * B[:, None, :]
    Uc, sc, Vc = torch.linalg.svd(C)
    r = s.shape[1]
    Un = e('nac,nav->ncv', Uc, torch.cat([U, ep[:, None]], 1))[:, :r]
    Wn = e('nca,nak->nck', Vc, torch.cat([W, eq[:, None]], 1))[:, :r]
    nu, nw = Un.norm(dim=-1).clamp_min(1e-30), Wn.norm(dim=-1).clamp_min(1e-30)
    return o, Un / nu[..., None], sc[:, :r] * nu * nw, Wn / nw[..., None]


def core(q, k, v, g, beta, st, r):
    if not ON or HRM.HR['ranks'] is None or r <= 0:
        return C0(q, k, v, g, beta, st, r)
    b, T, H, K = k.shape
    V = v.shape[-1]
    n = b * H
    nt = lambda x: x.permute(0, 2, 1, *range(3, x.dim())).reshape(n, T, *x.shape[3:])
    keep = keepmask(n, r)
    F_, Fi = met(b)
    qs, ks, vs, als, bes = nt(q), nt(k), nt(v), nt(g.exp()), nt(beta)
    o = torch.empty(n, T, V, device=q.device)
    t0 = 0
    if st is None:
        S0 = (bes[:, 0, None] * vs[:, 0])[:, :, None] * ks[:, 0, None, :]
        o[:, 0] = e('nvk,nk->nv', S0, qs[:, 0])
        U, s, W = handoff(S0, r)
        t0 = 1
    else:
        U, s, W = st['U'], st['s'], st['W']
    for t in range(t0, T):
        o[:, t], U, s, W = step(
            U.float(), s.float(), W.float(), qs[:, t], ks[:, t], vs[:, t], als[:, t], bes[:, t], F_, Fi
        )
        U, s, W = zr(U, s, W, keep)
        U, W = sr(U), sr(W)
    ST['bad'] += int((~torch.isfinite(o)).sum())
    I = torch.eye(r, device='cuda')
    d = [
        (
            (e('nak,nbk->nab', x.float(), x.float()) - I).abs()
            * (keep[:, :, None] & keep[:, None, :] & (s[:, :, None] > 0) & (s[:, None, :] > 0))
        ).amax((1, 2))
        for x in (U, W)
    ]
    ST['u'] += int((d[0] > 0.5).sum())
    ST['v'] += int((d[1] > 0.5).sum())
    ST['n'] += n
    return o.view(b, H, T, V).permute(0, 2, 1, 3), (U, s, W)


C0, H0 = FM._core, FM._handoff
FM._core, FM._handoff = core, handoff


def end():
    if ST['n']:
        print(
            f"[GDNFIN] nan/inf outputs {ST['bad']} | broken heads at the end of a call: U {ST['u']}, V {ST['v']} of {ST['n']}",
            flush=True,
        )


atexit.register(end)
print(
    f'[GDNFIN] on {ON} | Sigma FP32, U V stochastic rounding, seed {SEED} | metric {MP or "none (size based)"}',
    flush=True,
)
if __name__ == '__main__':
    s = sys.argv[1]
    s = s if os.path.exists(s) else os.path.join(os.path.dirname(os.path.abspath(__file__)), s)
    sys.argv = sys.argv[1:]
    runpy.run_path(s, run_name='__main__')
