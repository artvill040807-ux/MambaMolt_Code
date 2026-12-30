"""Runs a harness script with the final Mamba-2 kernels.

usage: final_kernel.py SCRIPT.py [arguments]      method name: rankfin:<allocation JSON>#<key>
"""

import json, os, runpy, sys, types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.realpath(__file__))
CODE = os.path.realpath(os.environ.get('CODE', os.path.join(HERE, '..', 'serving')))
sys.path[:0] = [HERE, CODE]
import torch, torch.nn.functional as F
import abl_modes, granite_common as GC  # abl_modes: PILOT_CHUNKS limits the number of texts (table 4)

ROW, TAU = os.environ.get('T4_ROW', ''), os.environ.get('TAU_TEST', '') == '1'
P0, S0, E0 = GC.parse_method, GC.Granite.set_method, GC.Granite.end


def ranks(m):
    f, k = m[8:].rsplit('#', 1)
    d = json.load(open(os.path.expanduser(f)))[k]
    return [list(map(int, d[a])) for a in sorted(d, key=int)]


def parse(m):
    if not m.startswith('rankfin:'):
        return P0(m)
    r = sum(ranks(m), [])
    return 'fin', sum(r) / len(r)


SCR = os.path.basename(sys.argv[1]) if len(sys.argv) > 1 else ''


def svd_exact(
    X, k=8, *a, **kw
):  # PPL starts from one token (rank-1 state), where the randomized SVD is not usable
    U, S, V = torch.linalg.svd(X.detach().double().cpu(), full_matrices=False)
    return (
        U[..., :k].mT.float().contiguous().to(X.device),
        S[..., :k].float().to(X.device),
        V[..., :k, :].float().contiguous().to(X.device),
    )


RWT, EXA = os.environ.get('FIN_RWT', ''), os.environ.get('FIN_BIG', '') == '1'


def load_f(L, H, N):
    F = torch.load(os.path.expanduser(RWT), map_location='cpu')['F'].double()
    assert F.shape == (L, H, N, N), F.shape
    return (F / F.pow(2).sum((-1, -2), keepdim=True).div(N).sqrt()).cuda()


class EX:  # exact truncation (FP64, no storage error); with RWT it truncates S P^1/2
    def __init__(s, G, m, B):
        R = ranks(m)
        s.B, s.n, s.cap, s.G = B, 0, None, G
        mx = next(x for x in G.model.modules() if hasattr(x, 'A_log'))
        s.NG = mx.n_groups
        assert len(R) == G.NL and len(R[0]) == GC.H and max(map(max, R)) <= 15
        s.m = (torch.arange(16, device='cuda') < torch.tensor(R, device='cuda')[..., None]).double()
        s.F = load_f(G.NL, GC.H, GC.N) if RWT else None
        s.U, s.Y = {}, {}
        s.bad = torch.zeros((), device='cuda', dtype=torch.long)
        print(f'[EXACT] {m} | RWT {RWT or "off"} | FP64, no storage error | batch {B}', flush=True)

    def begin(s, l, X):
        X = X.double()
        Z = X @ s.F[l] if s.F is not None else X
        U = (
            torch.linalg.svd(Z.flatten(0, 1).cpu(), full_matrices=False)[0][..., :16]
            .cuda()
            .view(*X.shape[:3], 16)
            * s.m[l][None, :, None]
        )
        s.U[l], s.Y[l] = U, U.mT @ X

    def layer(s, l, x, dt, db, A, D, q, c):
        H, P, N = GC.H, GC.P, GC.N
        b = x.shape[0]
        mv = lambda M, v: (M @ v[..., None])[..., 0]
        U, Y = s.U[l], s.Y[l]
        x = x.double().view(b, H, P)
        q, c = [z.double().view(b, s.NG, N).repeat_interleave(H // s.NG, 1) for z in (q, c)]
        dt = F.softplus(dt.double() + db.double()[None])[..., None]
        d = torch.exp(dt * A.double()[None, :, None])
        p = dt * x
        y = d * mv(U, mv(Y, c)) + p * (q * c).sum(-1, keepdim=True) + D.double()[None, :, None] * x
        a = mv(U.mT, p)
        r = p - mv(U, a)
        a2 = mv(U.mT, r)
        r = r - mv(U, a2)
        a = a + a2
        n = r.norm(dim=-1, keepdim=True)
        r = torch.where(n > 1e-14 * p.norm(dim=-1, keepdim=True), r / n.clamp_min(1e-300), 0.0)
        Y2 = d[..., None] * Y + a[..., None] * q[..., None, :]
        Y2[..., 15, :] = n * q
        U2 = U.clone()
        U2[..., 15] = r
        Z = Y2 @ s.F[l] if s.F is not None else Y2
        W = torch.linalg.eigh(Z @ Z.mT)[1].flip(-1) * s.m[l][None, :, None, :]
        s.U[l], s.Y[l] = U2 @ W, W.mT @ Y2
        return y.float().reshape(b, -1)


class BIG:  # ranks above 15 run in PyTorch, in the same order as the kernels
    def __init__(s, G, m, B):
        import rank4_check as R4

        R = ranks(m)
        k = R[0][0]
        assert all(x == k for r in R for x in r), 'uniform rank only'
        mx = next(x for x in G.model.modules() if hasattr(x, 'A_log'))
        s.NG, s.B, s.n, s.cap, s.G, s.k, s.L = mx.n_groups, B, 0, None, G, k, G.NL
        H, P, N = GC.H, GC.P, GC.N
        z = lambda *a, t=torch.float32: torch.zeros(s.L, B, H, *a, device='cuda', dtype=t)
        s.U, s.V, s.S = z(k, P, t=torch.float16), z(k, N, t=torch.float16), z(k)
        s.p, s.q, s.d = z(P), z(N), z()
        s.T = R4.TruncK123K(s.L * B * H, k=k, P=P, N=N, sweeps=6)
        F = load_f(s.L, H, N)
        s.F = F.float()
        s.P = (F @ F.mT).float()
        s.bad = torch.zeros((), device='cuda', dtype=torch.long)
        s.g = torch.Generator('cuda').manual_seed(int(os.environ.get('MOLT_SR_SEED', '0')))
        print(
            f'[BIG] {m} | uniform rank {k} | RWT {RWT} | Sigma FP32, U V SR | first SVD exact FP64 | batch {B}',
            flush=True,
        )

    def sr(s, x):
        m = x.abs()
        h = m.half()
        i = h.view(torch.int16)
        lo = torch.where(h.float() > m, i - 1, i)
        a, b = lo.view(torch.float16).float(), (lo + 1).view(torch.float16).float()
        y = torch.where(torch.rand(x.shape, device='cuda', generator=s.g) * (b - a) < m - a, lo + 1, lo).view(
            torch.float16
        )
        return torch.where(x < 0, -y, y)

    def begin(s, l, X):
        X = X.double()
        F = s.F[l].double()
        U, S, W = torch.linalg.svd((X @ F).cpu(), full_matrices=False)
        U, S = U[..., : s.k].cuda(), S[..., : s.k].cuda()
        on = S > 2**-19 * S.amax(-1, keepdim=True)
        V = (U.mT @ X) / S.clamp_min(1e-300)[..., None]
        s.U[l] = s.sr((U.mT * on[..., None]).float().contiguous())
        s.V[l] = s.sr((V * on[..., None]).float().contiguous())
        s.S[l] = (S * on).float()

    def layer(s, l, x, dt, db, A, D, q, c):
        H, P, N = GC.H, GC.P, GC.N
        b = x.shape[0]
        x = x.float().view(b, H, P)
        q, c = [z.float().view(b, s.NG, N).repeat_interleave(H // s.NG, 1) for z in (q, c)]
        dt = F.softplus(dt.float() + db[None])
        d = torch.exp(dt * A[None])
        p = dt[..., None] * x
        s.p[l], s.q[l], s.d[l] = p, q, d
        w = d[..., None] * s.S[l] * (s.V[l].float() @ c[..., None])[..., 0]
        y = (
            (w[..., None, :] @ s.U[l].float())[..., 0, :]
            + p * (q * c).sum(-1, keepdim=True)
            + D[None, :, None] * x
        )
        if l == s.L - 1:
            s.update()
        return y.reshape(b, -1)

    def update(s):
        U, V = s.U.float(), s.V.float()
        mv = lambda M, v: (M @ v[..., None])[..., 0]
        vm = lambda a, M: (a[..., None, :] @ M)[..., 0, :]
        Pm = lambda v: torch.einsum('lbhn,lhnm->lbhm', v, s.P)
        a = mv(U, s.p)
        r = s.p - vm(a, U)
        a2 = mv(U, r)
        r = r - vm(a2, U)
        a = a + a2
        n = r.norm(dim=-1)
        eu = r / n.clamp_min(1e-30)[..., None] * (n > 1e-30)[..., None]
        g = mv(V, Pm(s.q))
        t = s.q - vm(g, V)
        g2 = mv(V, Pm(t))
        t = t - vm(g2, V)
        g = g + g2
        m = (t * Pm(t)).sum(-1).clamp_min(0).sqrt()
        ev = t / m.clamp_min(1e-30)[..., None] * (m > 1e-30)[..., None]
        av, bv = torch.cat([a, n[..., None]], -1), torch.cat([g, m[..., None]], -1)
        K = torch.diag_embed(F.pad(s.d[..., None] * s.S, (0, 1))) + av[..., :, None] * bv[..., None, :]
        k = s.k
        T = s.T
        T.W.copy_(K.reshape(-1, (k + 1) ** 2).T)
        T.k2()
        torch.cuda.synchronize()
        sv, ix = T.Sv.T.sort(-1, descending=True)
        sv, ix = sv[:, :k], ix[:, None, :k].expand(-1, k + 1, k)
        sh = s.S.shape[:3]
        tk = lambda Z: Z.T.reshape(-1, k + 1, k + 1).gather(2, ix).mT.reshape(*sh, k, k + 1)
        Un, Vn = tk(T.Uc) @ torch.cat([U, eu[..., None, :]], -2), tk(T.R) @ torch.cat(
            [V, ev[..., None, :]], -2
        )
        sv = sv.reshape(*sh, k)
        nu = Un.norm(dim=-1).clamp_min(1e-30)
        nv = torch.einsum('lbhrn,lhnm->lbhrm', Vn, s.F).norm(dim=-1).clamp_min(1e-30)
        on = sv > 2**-19 * sv.amax(-1, keepdim=True)
        s.U, s.V, s.S = (
            s.sr(Un / nu[..., None] * on[..., None]),
            s.sr(Vn / nv[..., None] * on[..., None]),
            sv * nu * nv * on,
        )


if 'ruler' in SCR:  # handoff of long prompts: eigh again in FP64 only when it does not converge
    import ho_split as HS, fast_handoff2 as H2_

    class L_:
        def __getattr__(s, k):
            return getattr(torch.linalg, k)

        def eigh(s, T):
            return None, H2_._eigh_safe(T)

    class X_:
        linalg = L_()

        def __getattr__(s, k):
            return getattr(torch, k)

    HS.torch = X_()


class FIN:
    def __init__(s, G, m, B):
        import hr_dec as D, hr_store as S, hr_vllm as V, fast_handoff2 as H2

        for x in (D, S, V, H2):
            assert os.path.realpath(x.__file__).startswith(CODE + '/'), x.__file__
        e = lambda k: os.environ.get(k, '')
        st = (
            ('4', '1', '1', '1')
            if not (TAU or ROW in ('on', 'fu'))
            else ('0', '0', e('MOLT_ZROW'), e('MOLT_ZROW'))
        )
        new = ROW not in ('on', 'fu', 'st')
        assert (
            (S.S32, S.SR) == (new, new)
            and (e('MOLT_GS2'), e('MOLT_K3_NOGS'), e('MOLT_ZROW'), e('MOLT_ZROW_V')) == st
            and (e('MOLT_GROUP'), e('HR_K3G')) == ('6', '1')
            and not e('HR_SWEEPS')
            and ROW in ('', 'on', 'fu', 'st', 'sr')
        ), 'kernel switches do not match the row'
        R = ranks(m)
        mx = next(x for x in G.model.modules() if hasattr(x, 'A_log'))
        assert len(R) == G.NL and len(R[0]) == GC.H, (len(R), len(R[0]), G.NL, GC.H)
        s.D, s.top, s.B = (
            D,
            (H2.topk_svd if 'ruler' in sys.argv[0] + ' '.join(sys.argv[1:2]) + SCR else svd_exact),
            B,
        )
        print(
            '[FIN] first SVD:',
            'fast (long prompt)' if s.top is H2.topk_svd else 'exact FP64 (1-token prefill)',
            flush=True,
        )
        s.t = D.HRTables(R, H=GC.H, P=GC.P, N=GC.N)
        s.d = None
        if RWT:
            import hr_mambap as MP

            assert e('HR_QB_GRP') == '1' and os.path.realpath(MP.__file__).startswith(CODE + '/')
            s.d = MP.HRMambaPDecoder(
                s.t,
                B,
                G=6,
                overlap=e('MOLT_OVERLAP') == '1',
                NG=mx.n_groups,
                metric=MP.load_metric(os.path.expanduser(RWT), G.NL, GC.H, GC.N, GC.H // mx.n_groups, 'cuda'),
            )
            s.ho = lambda x, i, c, l: MP.handoff_p(s.d, s.top, x, i, c, l)
        else:
            s.d = D.HRGroupDecoder(
                s.t,
                B,
                G=1 if ROW == 'on' else 6,
                overlap=ROW != 'on' and e('MOLT_OVERLAP') == '1',
                NG=mx.n_groups,
            )
            s.ho = lambda x, i, c, l: D.hr_handoff(s.t, s.top, x, i, c, l)
        if ROW == 'on':
            import read_after

            read_after.install(s.d, 'mamba')
        print('[FIN] RWT', RWT or 'off', type(s.d).__name__, 'overlap', e('MOLT_OVERLAP'), flush=True)
        s.c = torch.zeros(G.NL, B, s.t.RTMAX * (GC.P + GC.N + S.SX), device='cuda', dtype=torch.float16)
        s.y = torch.zeros(G.NL, B, GC.H * GC.P, device='cuda')
        s.i = torch.arange(B, device='cuda', dtype=torch.int32)
        s.bad = torch.zeros((), device='cuda', dtype=torch.long)
        s.n = 0
        s.cap = None
        print(
            f'[FIN] {m} | kernel {CODE} | mean rank {sum(map(sum, R)) / G.NL / GC.H:.4f} max {max(map(max, R))} | {G.NL} layers x {GC.H} heads, P {GC.P}, N {GC.N}, groups {mx.n_groups} | batch {B} | Sigma FP32 {S.S32}, SR {S.SR} seed {S.SEED}',
            flush=True,
        )


def ref(G, state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, **kw):
    b, h, p = x.shape
    f = G.fin
    k = state.data_ptr()
    assert b == f.B and dt_softplus and dt_bias is not None and D is not None
    l = G.layer_of.setdefault(k, len(G.layer_of))
    dt = (dt[..., 0] if dt.dim() == 3 else dt).reshape(b, h).contiguous()
    A1, D1 = [v.float().reshape(h, -1) for v in (A, D)]
    db = dt_bias.float().reshape(h, -1)  # [h] or [h, p], depending on the model version
    if f.n < G.NL:
        for nm, v in (('A', A1), ('D', D1), ('dt_bias', db)):
            assert (v == v[:, :1]).all(), f'{nm} differs inside a head: {tuple(v.shape)}'
        assert state.dtype == torch.float32, f'state is {state.dtype}'
    a = [v.reshape(b, -1).contiguous() for v in (x, B, C)]
    q = [db[:, 0].contiguous(), A1[:, 0].contiguous(), D1[:, 0].contiguous()]
    if l not in G.fact:
        if f.cap is not None:
            f.cap['state'].append(state.float().cpu().clone())
            f.cap['par'].append([v.cpu() for v in q])
        (f.begin(l, state) if EXA else f.ho(state.float().contiguous(), f.i.long(), f.c[l], l))
        G.fact[l] = True
    y = f.layer(l, a[0], dt, *q, a[1], a[2]) if EXA else f.y[l]
    None if EXA else f.d.layer(l, f.c[l], f.i, a[0], dt, *q, a[1], a[2], y)
    f.bad += (~torch.isfinite(y)).sum()
    f.n += 1
    if f.cap is not None and len(f.cap['in']) < f.cap['max']:
        f.cap['in'].append([v.cpu().clone() for v in (a[0], dt, a[1], a[2])])
        f.cap['out'].append(y.cpu().clone())
    y = y.view(b, h, p)
    y = y if z is None else y * F.silu(z.float())
    return y.to(x.dtype)


def setm(G, m, batch):
    G.fin = None
    S0(G, m, batch)
    torch.cuda.empty_cache()
    if G.mode == 'fin':
        G.fin = (BIG if EXA else FIN)(G, m, batch)
        G._ref = types.MethodType(ref, G)
    else:
        G.__dict__.pop('_ref', None) if G.mode != 'hr' else None


def end(G):
    E0(G)
    if getattr(G, 'fin', None) is not None and int(G.fin.bad):
        raise SystemExit(f'[STOP] nan/inf in {int(G.fin.bad)} kernel outputs')


GC.parse_method, GC.Granite.set_method, GC.Granite.end = parse, setm, end
if __name__ == '__main__':
    s = sys.argv[1]
    s = s if os.path.exists(s) else os.path.join(HERE, s)
    sys.argv = sys.argv[1:]
    sys.modules['fin'] = sys.modules['__main__']
    runpy.run_path(s, run_name='__main__')
