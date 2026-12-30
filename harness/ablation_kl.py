"""KL on AIME 2026 solutions (App. D.2): KL(Dense || row) per token for the rows of Table 4, BF16 weights.

usage: ablation_kl.py nano|qwen ROW[,ROW] OUT.pt
"""

import importlib, json, os, sys, time

W, ROWS, OUT = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('RESULTS', os.path.join(HERE, '..', 'results'))
SV = os.path.realpath(os.path.join(HERE, '..', 'serving'))
SEED = int(os.environ.get('SR_SEED', '0'))
nb, nm, dv = 4, len(ROWS), 'cuda'
TEXTS = f'{RES}/kl_texts/{W}.json'
if not os.path.isfile(TEXTS):
    sys.exit(
        f'[STOP] {TEXTS} not found. The AIME 2026 texts are not included (copyright). '
        'Make them from Dense solutions; the file format is in the README, section "Table 4".'
    )
D = json.load(open(TEXTS))
assert len(D['tokens']) == nb and len({len(t) for t in D['tokens']}) == 1, f'{TEXTS}: needs {nb} token lists of equal length'
if W == 'nano':
    os.environ.update(WQ='none', KVQ='0', DENSE_FP16='0', CGS2='0', REORTHO='0', PREFILL_Q='0')
    import torch, granite_common as GC

    torch.set_grad_enabled(False)
    G = GC.Granite()
    HM = importlib.import_module('transformers.models.nemotron_h.modeling_nemotron_h')
    MX = [m for m in G.model.modules() if hasattr(m, 'A_log')]
    L, H, N, P, NG, K, V = len(MX), 128, 128, 80, 8, 128, 80
    assert L == 27
    SCAN = HM.mamba2_chunk_scan
else:
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_grad_enabled(False)
    QM = importlib.import_module('transformers.models.qwen3_5.modeling_qwen3_5')
    model = AutoModelForCausalLM.from_pretrained(os.environ['MODEL'], dtype=torch.bfloat16).to(dv).eval()
    MX = [m for m in model.modules() if hasattr(m, 'in_proj_a') and hasattr(m, 'A_log')]
    L, H, N, P, NG, K, V = len(MX), 32, 128, 128, 16, 128, 128
    assert L == 24
import torch.nn.functional as F

sys.path.insert(0, SV)
import read_after

T = min(int(os.environ.get('KL_LEN', '24576')), len(D['tokens'][0]))
X = torch.tensor(D['tokens'], device=dv)[:, :T]
assert X.shape == (nb, T)
print(f"[TEXT] AIME 2026 problems {D['problems']} (from 0) x {T} tokens", flush=True)
fl = lambda g: torch.stack([g(m).float() for m in MX]).cuda().contiguous()
DB = fl(lambda m: m.dt_bias)
AL = fl(lambda m: -torch.exp(m.A_log)) if W == 'nano' else fl(lambda m: m.A_log)
DK = fl(lambda m: m.D) if W == 'nano' else None
idx = torch.arange(1, nb + 1, device=dv, dtype=torch.int32)


def ranks():
    d = next(
        v for k, v in json.load(open(f'{RES}/bf16/alloc_{W}.json')).items() if W == 'qwen' or k == 'shed4'
    )
    return [list(map(int, d[a])) for a in sorted(d, key=int)]


PSP = os.environ.get('HR_PSPLIT', '0')


class Kernel:  # MambaMolt decoder with the switches of one row
    def __init__(s, row):
        for z in [
            z
            for z, m in list(sys.modules.items())
            if (getattr(m, '__file__', None) or '').startswith(SV + '/')
        ]:
            del sys.modules[z]  # switches are read at import
        st, new, on = row not in ('online', 'fusion'), row in ('store', 'hrc', 'final'), row == 'online'
        z = '1' if st else '0'
        os.environ.update(
            MOLT_ZROW=z,
            MOLT_ZROW_V=z,
            MOLT_GS2='4' if st else '0',
            MOLT_K3_NOGS=z,
            MOLT_S32=str(int(new)),
            MOLT_SR=str(int(new)),
            MOLT_SR_SEED=str(SEED),
            HR_PSPLIT=PSP if st else '0',
        )
        import hr_dec as HD, hr_store as S

        assert HD.__file__.startswith(SV) and (S.S32, S.SR, S.SEED) == (new, new, SEED) and HD.K3G
        rk = ranks() if row in ('hrc', 'final') else [[4 if W == 'nano' else 8] * H] * L
        t = HD.HRTables(rk, H=H, P=P, N=N, dev=dv)
        g = 1 if on else 6
        if W == 'nano':
            s.d = HD.HRGroupDecoder(t, nb, G=g, sweeps=6, overlap=False, NG=NG, verbose=False)
        else:
            s.d = importlib.import_module('hr_gdnp' if row == 'final' else 'hr_gdn').HRGdnDecoder(
                t, nb, G=g, sweeps=6, overlap=False, NG=NG, verbose=False
            )
            s.d.W_READ = 1
            assert s.d.g_eff(nb * H) == g
        s.F = torch.zeros(L, nb + 1, t.RTMAX * (P + N + S.SX), device=dv, dtype=torch.float16)
        s.y = torch.zeros(L, nb, H * P, device=dv)
        if on:
            read_after.install(s.d, 'mamba' if W == 'nano' else 'gdn')
        print(
            f'[ROW] {row}: mean rank {sum(map(sum, rk)) / L / H:.4f}, max {max(map(max, rk))}, stabilization {st}, FP32 Sigma and stochastic rounding {new}, RWT {W == "qwen" and row == "final"}',
            flush=True,
        )

    def layer(s, l, i):
        (
            s.d.layer(l, s.F[l], idx, i[0], i[1], DB[l], AL[l], DK[l], i[2], i[3], s.y[l])
            if W == 'nano'
            else s.d.layer(l, s.F[l], idx, i[0], i[1], i[2], AL[l], DB[l], s.y[l])
        )
        return s.y[l]


class Dense:  # dense16: FP16 state; fixed: fixed basis with the memory of the uniform-rank rows
    def __init__(s, row):
        s.r = 0 if row == 'dense16' else 10 if W == 'nano' else 16
        s.S = torch.zeros(L, nb, H, V, s.r if s.r and W == 'nano' else K, device=dv)
        if s.r:
            b = torch.load(
                f"{RES}/abl_build_20261106/{'nano9b_it' if W == 'nano' else 'qwen35_it'}/fix_basis.pt",
                map_location='cpu',
                weights_only=False,
            )
            b = b['basis'] if W == 'nano' else torch.stack([b[l] for l in sorted(b)])
            s.B = b[..., : s.r].float().to(dv)
            assert s.B.shape == (L, H, K, s.r)
        print(f'[ROW] {row}: rank {s.r or "full"}', flush=True)

    def layer(s, l, i):
        if W == 'nano':
            x, q, z = i[0].float().view(nb, H, V), *[
                w.float().view(nb, NG, K).repeat_interleave(H // NG, 1) for w in i[2:]
            ]
            dt = F.softplus(i[1].float() + DB[l])
            if s.r:
                q, z = (q[:, :, None] @ s.B[l])[:, :, 0], (z[:, :, None] @ s.B[l])[:, :, 0]
            S = (
                s.S[l] * torch.exp(dt * AL[l])[..., None, None]
                + (dt[..., None] * x)[..., None] * q[:, :, None]
            )
            s.S[l] = S.half().float()
            return ((S @ z[..., None])[..., 0] + DK[l][:, None] * x).reshape(nb, -1)
        x = i[0].float()
        q, k = [
            (z / (z.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 1)
            for z in (x[:, :2048].view(nb, 16, K), x[:, 2048:4096].view(nb, 16, K))
        ]
        v = x[:, 4096:].view(nb, H, V)
        a = torch.exp(-AL[l].exp() * F.softplus(i[1].float() + DB[l]))
        be = torch.sigmoid(i[2].float())[..., None]
        S = s.S[l] * a[..., None, None]
        S = S + (be * (v - (S @ k[..., None])[..., 0]))[..., None] * k[:, :, None]
        S = (S @ s.B[l]) @ s.B[l].mT if s.r else S
        s.S[l] = S if s.r else S.half().float()
        return ((S @ q[..., None])[..., 0] * K**-0.5).reshape(nb, -1)


D_ = [(Dense if r in ('dense16', 'fixed') else Kernel)(r) for r in ROWS]
bad = torch.zeros(nm, device=dv)
c = [0]
B0 = (nm + 1) * nb
XX = X.repeat(nm + 1, 1)


def run(l, i):  # i: layer inputs of [Dense, rows...]; returns the row outputs
    r = []
    for m, d in enumerate(D_):
        y = d.layer(l, [z[(m + 1) * nb : (m + 2) * nb].contiguous() for z in i])
        bad[m] += (~torch.isfinite(y)).sum()
        r.append(y.clone())
    return torch.cat(r)


if W == 'nano':
    SSU = G._ssu_k

    def prep(x, dt, B, C):
        dt = dt[..., 0] if dt.dim() == 3 and dt.shape[-1] == P else dt
        assert dt.reshape(B0, -1).shape[1] == H
        return [z.reshape(B0, -1).contiguous() for z in (x, dt, B, C)]

    def first(x, dt, A, B, C, *a, **k):
        l = c[0]
        c[0] += 1
        assert x.shape[1] == 1
        run(l, prep(x[:, 0], dt[:, 0], B[:, 0], C[:, 0]))
        return SCAN(x, dt, A, B, C, *a, **k)

    def step(state, x, dt, A, B, C, D=None, dt_bias=None, **kw):
        l = c[0]
        c[0] += 1
        assert state.dtype == torch.float32 and state.shape[0] == B0
        o = SSU(state, x, dt, A, B, C, D, z=None, dt_bias=dt_bias, dt_softplus=True)
        y = run(l, prep(x, dt, B, C))
        o[nb:] = y.view(nm * nb, *o.shape[1:]).to(o.dtype)
        return o

    HM.mamba2_chunk_scan = first
    lg, kv = G.prefill(XX[:, :1])
    HM.mamba2_chunk_scan = SCAN
    HM.mamba2_selective_state_update = step
    fwd = lambda t: G.step(XX[:, t : t + 1], kv, t)
else:
    AB = [[None, None] for _ in range(L)]
    CH, RC = QM.torch_chunk_gated_delta_rule, QM.torch_recurrent_gated_delta_rule
    for l, m in enumerate(MX):
        m.in_proj_a.register_forward_hook(lambda _m, _i, o, l=l: AB[l].__setitem__(0, o))
        m.in_proj_b.register_forward_hook(lambda _m, _i, o, l=l: AB[l].__setitem__(1, o))

    def prep(l, q, k, v):
        return [
            torch.cat([q[:, 0, ::2].flatten(1), k[:, 0, ::2].flatten(1), v[:, 0].flatten(1)], -1),
            AB[l][0][:, 0],
            AB[l][1][:, 0],
        ]

    def first(q, k, v, *a, **kw):
        l = c[0]
        c[0] += 1
        assert kw['use_qk_l2norm_in_kernel'] and q.shape[1] == 1 and torch.equal(q[:, :, ::2], q[:, :, 1::2])
        run(l, prep(l, q, k, v))
        return CH(q, k, v, *a, **kw)

    def step(*a, **kw):
        g = lambda s, i: kw[s] if s in kw else a[i]
        l = c[0]
        c[0] += 1
        o = RC(*a, **kw)
        y = run(l, prep(l, g('query', 0), g('key', 1), g('value', 2)))
        return torch.cat([o[0][:nb], y.view(nm * nb, *o[0].shape[1:]).to(o[0].dtype)]), o[1]

    QM.torch_chunk_gated_delta_rule, QM.torch_recurrent_gated_delta_rule = first, step
    r = model(input_ids=XX[:, :1], use_cache=True, logits_to_keep=1)
    kv, lg = r.past_key_values, r.logits[:, -1]

    def fwd(t):
        global kv
        r = model(input_ids=XX[:, t : t + 1], past_key_values=kv, use_cache=True)
        kv = r.past_key_values
        return r.logits[:, -1]


assert c[0] == L
kl = torch.zeros(nm, nb, T - 2, device=dv)
t0 = time.time()
for t in range(1, T - 1):
    lp = F.log_softmax(lg.float().view(nm + 1, nb, -1), -1)
    kl[:, :, t - 1] = (lp[0].exp() * (lp[0] - lp[1:])).sum(-1)
    c[0] = 0
    lg = fwd(t)
    assert c[0] == L
    if t in (50, 200) or t % 4000 == 0:
        torch.cuda.synchronize()
        print(
            f'[T] {t}/{T} {(time.time() - t0) / t * 1e3:.0f} ms per token | '
            + ' '.join(f'{a} {b:.5f}' for a, b in zip(ROWS, kl[:, :, :t].mean((1, 2)).tolist())),
            flush=True,
        )
torch.save(dict(rows=ROWS, problems=D['problems'], T=T, kl=kl.cpu(), bad=bad.cpu()), OUT)
for m, a in enumerate(ROWS):
    print(
        f'[KL] {a} KL {kl[m].mean():.5f} | by text '
        + ' '.join(f'{z:.5f}' for z in kl[m].mean(-1).tolist())
        + f' | nan/inf {int(bad[m])} | {T} tokens, {time.time() - t0:.0f}s',
        flush=True,
    )
