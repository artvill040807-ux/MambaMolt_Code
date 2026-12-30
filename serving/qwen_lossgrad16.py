#!/usr/bin/env python3
"""HRC loss scores for Qwen3.5 (same score as harness/ha_lossgrad16.py)."""

import argparse, os, sys, time, importlib
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
dev = "cuda"
REC, CUR = {}, [None]


def l2n(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


_STE = {}


def _ste_alloc():
    """QSTE_ALLOC: compress values with this allocation in the forward pass (straight-through)"""
    if "A" not in _STE:
        import json

        p = os.environ.get("QSTE_ALLOC", "")
        if p:
            d = json.load(open(p))
            a = d[list(d)[0]]
            _STE["A"] = [a[k] for k in sorted(a, key=int)]
            print(
                f"[QSTE] compressed forward (straight-through): {p} | layers {len(_STE['A'])} | mean rank {np.mean([x for r in _STE['A'] for x in r]):.3f}",
                flush=True,
            )
        else:
            _STE["A"] = None
    return _STE["A"]


@torch.no_grad()
def ste_compress(l, query, key, value, g, beta, o):
    """Output of layer l with the compressed state [b, T, HV, V]"""
    from hr_dec import HRTables
    from hr_gdn import HRGdnDecoder

    b, T, HV, Kd = key.shape
    V = value.shape[-1]
    if (l, b) not in _STE:
        tab = HRTables([_STE["A"][l]], H=HV, P=V, N=Kd, dev=dev)
        _STE[l, b] = (tab, HRGdnDecoder(tab, b, G=1, overlap=False, NG=HV))
    tab, dec = _STE[l, b]
    qkv = torch.cat(
        [query.reshape(b, T, -1), key.reshape(b, T, -1), value.reshape(b, T, -1)], -1
    ).contiguous()
    gf, be = g.float(), beta.float()
    ng = (-gf).clamp_min(0)
    a_in = torch.where(ng > 20, ng, torch.log(torch.expm1(ng))).contiguous()
    b_in = (torch.log(be) - torch.log1p(-be)).contiguous()
    k0 = l2n(key[:, 0].float())
    v0 = value[:, 0].float()
    S0 = (be[:, 0, :, None] * v0)[..., None] * k0[
        :, :, None, :
    ]  # exact state after the first token [b, HV, V, Kd]
    Uf, sf, Vh = torch.linalg.svd(S0.reshape(b * HV, V, Kd))
    K = 16
    U = Uf[..., :K].mT.reshape(b, HV, K, V)
    W = Vh[:, :K].reshape(b, HV, K, Kd)
    Sg = sf[:, :K].reshape(b, HV, K)
    pk, RT = tab.pack[0], tab.RT[0]
    rh, rj = pk["rows_h"], pk["rows_j"]
    cache = torch.zeros(b, RT * (V + Kd + 1), device=dev, dtype=torch.float16)
    cache[:, : RT * V] = U[:, rh, rj].reshape(b, -1).half()
    cache[:, RT * V : RT * (V + Kd)] = W[:, rh, rj].reshape(b, -1).half()
    cache[:, RT * (V + Kd) :] = Sg[:, rh, rj].half()
    idx = torch.arange(b, device=dev, dtype=torch.int32)
    z = torch.zeros(HV, device=dev)
    out = torch.empty(b, HV * V, device=dev)
    oc = o.detach().float().clone()  # t=0 is exact (prefill)
    for t in range(1, T):
        dec.layer(0, cache, idx, qkv[:, t], a_in[:, t], b_in[:, t], z, z, out)
        oc[:, t] = out.view(b, HV, V)
    if os.environ.get("QSTE_DEBUG", "0") == "1" and l in (0, 5, 11, 17, 23) and not _STE.get(("dbg", l)):
        _STE[("dbg", l)] = True
        rk = torch.tensor(_STE["A"][l], device=dev)
        msg = []
        for r in rk.unique().tolist():
            tu = HRTables([[r] * HV], H=HV, P=V, N=Kd, dev=dev)
            du = HRGdnDecoder(tu, b, G=1, overlap=False, NG=HV)
            cu = torch.zeros(b, HV * r * (V + Kd + 1), device=dev, dtype=torch.float16)
            cu[:, : HV * r * V] = U[:, :, :r].reshape(b, -1).half()
            cu[:, HV * r * V : HV * r * (V + Kd)] = W[:, :, :r].reshape(b, -1).half()
            cu[:, HV * r * (V + Kd) :] = Sg[:, :, :r].reshape(b, -1).half()
            ou = o.detach().float().clone()
            for t in range(1, T):
                du.layer(0, cu, idx, qkv[:, t], a_in[:, t], b_in[:, t], z, z, out)
                ou[:, t] = out.view(b, HV, V)
            hm = rk == r
            d = (
                (
                    (oc[:, 1:, hm] - ou[:, 1:, hm]).square().sum()
                    / ou[:, 1:, hm].square().sum().clamp_min(1e-30)
                )
                .sqrt()
                .item()
            )
            msg.append(f"rank {r}: {int(hm.sum())} heads, STE vs uniform decoder difference {d:.2e}")
        print(f"[QSTE-DBG] layer {l} | " + " | ".join(msg), flush=True)
    return oc


def wrap_core(orig):
    def core(query, key, value, *args, g=None, beta=None, **kw):
        assert kw.get("use_qk_l2norm_in_kernel", False), "expects use_qk_l2norm_in_kernel=True"
        out = orig(query, key, value, *args, g=g, beta=beta, **kw)
        o = out[0] if isinstance(out, tuple) else out
        l = CUR[0]
        if l is not None and torch.is_grad_enabled() and o.requires_grad:
            r = REC[l] = dict(
                q=query.detach(),
                k=key.detach(),
                v=value.detach(),
                g=g.detach().float(),
                beta=beta.detach().float(),
                o=o.detach().float(),
            )
            if _ste_alloc() is not None:  # compressed forward, gradients of the exact path
                oc = ste_compress(l, query, key, value, g, beta, o)
                o2 = o + (oc.to(o.dtype) - o).detach()
                out = (o2,) + tuple(out[1:]) if isinstance(out, tuple) else o2
                o = o2
            o.register_hook(lambda gr, r=r: r.__setitem__("grad", gr.detach().float()))
        return out

    return core


@torch.no_grad()
def engine_pass(NL, ranks, warmup, every, s16, slg, rec_err):
    """exact GDN recurrence (fp32) + rank-r MambaMolt emulation; accumulate per-head scores."""
    kmax = max(ranks)
    b, T, HV, Kd = REC[0]["k"].shape
    V = REC[0]["v"].shape[-1]
    BH = b * HV
    scale = Kd**-0.5
    ts = set(range(warmup, T, every))
    nmeas = 0
    for l in range(NL):
        r = REC[l]
        q = (l2n(r["q"].float()) * scale).reshape(b, T, HV, Kd)
        k = l2n(r["k"].float())
        v = r["v"].float()
        al = torch.exp(r["g"])
        be = r["beta"]
        gr = r["grad"]
        S = torch.zeros(b, HV, V, Kd, device=dev)
        st = {}  # rank -> (U [BH,k,V], s [BH,k], W [BH,k,K]) stored fp16
        err_num = err_den = 0.0
        for t in range(T):
            qt, kt, vt = q[:, t], k[:, t], v[:, t]
            at, bt = al[:, t, :, None, None], be[:, t, :, None]
            S0 = S
            S = (
                at * S0
                + (bt * (vt - (at[..., 0] * torch.einsum("bhvk,bhk->bhv", S0, kt))))[..., None]
                * kt[:, :, None, :]
            )
            o = torch.einsum("bhvk,bhk->bhv", S, qt)
            if t % 64 == 0:
                err_num = max(
                    err_num, ((o - r["o"][:, t]).norm() / r["o"][:, t].norm().clamp_min(1e-30)).item()
                )
            if t == 0:  # = the prefill of evaluation -> handoff (top-k SVD, stored in fp16)
                Uf, sf, Vh = torch.linalg.svd(S.reshape(BH, V, Kd))
                for kk in ranks:
                    st[kk] = (Uf[..., :kk].mT.half(), sf[:, :kk].half(), Vh[:, :kk].half())
                continue
            qf, kf, vf = qt.reshape(BH, Kd), kt.reshape(BH, Kd), vt.reshape(BH, V)
            a1, b1 = al[:, t].reshape(BH), be[:, t].reshape(BH)
            meas = t in ts
            if meas:
                gt = gr[:, t]
                Uf, sf, Vh = torch.linalg.svd(S.reshape(BH, V, Kd))
                for j, kk in enumerate(ranks):  # ideal rank-k truncation
                    ok = torch.einsum("nvr,nr,nrk,nk->nv", Uf[..., :kk], sf[:, :kk], Vh[:, :kk], qf).reshape(
                        b, HV, V
                    )
                    slg[l, :, j] += (gt * (ok - o)).sum(-1).double().square().sum(0)
            for j, kk in enumerate(ranks):
                U, s, W = (x.float() for x in st[kk])
                Sk = torch.einsum("nrv,nr->nv", U, s * torch.einsum("nrk,nk->nr", W, kf))
                u = b1[:, None] * (vf - a1[:, None] * Sk)
                y = a1[:, None] * torch.einsum("nrv,nr->nv", U, s * torch.einsum("nrk,nk->nr", W, qf)) + u * (
                    kf * qf
                ).sum(-1, keepdim=True)
                if meas:
                    s16[l, :, j] += (gt * (y.reshape(b, HV, V) - o)).sum(-1).double().square().sum(0)
                ap = torch.einsum("nrv,nv->nr", U, u)
                rp = u - torch.einsum("nr,nrv->nv", ap, U)
                bp = rp.norm(dim=-1)
                ep = rp / bp.clamp_min(1e-30)[:, None]
                aq = torch.einsum("nrk,nk->nr", W, kf)
                rq = kf - torch.einsum("nr,nrk->nk", aq, W)
                bq = rq.norm(dim=-1)
                eq = rq / bq.clamp_min(1e-30)[:, None]
                a_ = torch.cat([ap, bp[:, None]], 1)
                b_ = torch.cat([aq, bq[:, None]], 1)
                C = torch.diag_embed(F.pad(a1[:, None] * s, (0, 1))) + a_[:, :, None] * b_[:, None, :]
                Uc, sc, Vch = torch.linalg.svd(C)
                Un = torch.einsum("nac,nav->ncv", Uc, torch.cat([U, ep[:, None]], 1))[:, :kk]
                Wn = torch.einsum("nca,nak->nck", Vch, torch.cat([W, eq[:, None]], 1))[:, :kk]
                nu, nw = Un.norm(dim=-1).clamp_min(1e-30), Wn.norm(dim=-1).clamp_min(1e-30)
                st[kk] = (
                    (Un / nu[..., None]).half(),
                    (sc[:, :kk] * nu * nw).half(),
                    (Wn / nw[..., None]).half(),
                )
            if meas and l == 0:
                nmeas += b
        rec_err[l] = max(rec_err[l], err_num)
    return nmeas


_DEC = {}
IDEAL = [False]
PS = [None]


@torch.no_grad()
def engine_pass_kernel(NL, ranks, warmup, every, s16, slg, rec_err):
    """All layers in one batch, with the serving kernels as the rank-r path"""
    QENG_CAL = os.environ.get("QCAL_ENG", "molt")  # hr: decoder of hr_gdn.py
    print(f"[QCAL] calibration engine = {QENG_CAL}", flush=True)
    if QENG_CAL == "hr":
        from hr_dec import HRTables
        from hr_gdn import HRGdnDecoder
    else:
        from molt_gdn import GdnGroupDecoder
    b, T, HV, Kd = REC[0]["k"].shape
    V = REC[0]["v"].shape[-1]
    R = NL * b
    RH = R * HV
    scale = Kd**-0.5
    ts = set(range(warmup, T, every))
    nmeas = 0
    st = lambda key: torch.cat([REC[l][key] for l in range(NL)], 0)  # [NL*b, ...] layer-major
    qkv = torch.cat(
        [st("q").reshape(R, T, -1), st("k").reshape(R, T, -1), st("v").reshape(R, T, -1)], -1
    ).contiguous()
    g, be = st("g"), st("beta")
    ng = (-g).clamp_min(0)
    a_in = torch.where(ng > 20, ng, torch.log(torch.expm1(ng))).contiguous()  # softplus^-1(-g)
    b_in = (torch.log(be) - torch.log1p(-be)).contiguous()  # logit(beta)
    al = torch.exp(g)
    idx = torch.arange(R, device=dev, dtype=torch.int32)
    z = torch.zeros(HV, device=dev)
    for kk in ranks:
        if (kk, R) not in _DEC:
            _DEC[kk, R] = (
                HRGdnDecoder(HRTables([[kk] * HV], H=HV, P=V, N=Kd, dev=dev), R, G=1, overlap=False, NG=HV)
                if QENG_CAL == "hr"
                else GdnGroupDecoder(R, 1, G=1, overlap=False, H=HV, k=kk, P=V, N=Kd, NG=HV)
            )
    cache = {kk: torch.zeros(R, HV * kk * (V + Kd + 1), device=dev, dtype=torch.float16) for kk in ranks}
    out = torch.empty(R, HV * V, device=dev)
    S = torch.zeros(R, HV, V, Kd, device=dev)
    err = torch.zeros(NL, device=dev)
    PS[0] = torch.zeros(NL, b, HV, len(ranks), dtype=torch.float64, device=dev)
    for t in range(T):
        qt = l2n(qkv[:, t, : HV * Kd].float().view(R, HV, Kd)) * scale
        kt = l2n(qkv[:, t, HV * Kd : 2 * HV * Kd].float().view(R, HV, Kd))
        vt = qkv[:, t, 2 * HV * Kd :].float().view(R, HV, V)
        at, bt = al[:, t, :, None, None], be[:, t, :, None]
        S = (
            at * S
            + (bt * (vt - at[..., 0] * torch.einsum("rhvk,rhk->rhv", S, kt)))[..., None] * kt[:, :, None, :]
        )
        o = torch.einsum("rhvk,rhk->rhv", S, qt)
        if t % 64 == 0:
            ref = torch.cat([REC[l]["o"][:, t] for l in range(NL)], 0)
            e = (o - ref).reshape(NL, -1).norm(dim=1) / ref.reshape(NL, -1).norm(dim=1).clamp_min(1e-30)
            err = torch.maximum(err, e)
        if t == 0:  # handoff: top-k SVD -> fp16 slot [U | W | S]
            Uf, sf, Vh = torch.linalg.svd(S.reshape(RH, V, Kd))
            for kk in ranks:
                u_, w_ = HV * kk * V, HV * kk * Kd
                c = cache[kk]
                c[:, :u_] = Uf[..., :kk].mT.reshape(R, -1).half()
                c[:, u_ : u_ + w_] = Vh[:, :kk].reshape(R, -1).half()
                c[:, u_ + w_ :] = sf[:, :kk].reshape(R, -1).half()
            continue
        meas = t in ts
        if meas:
            gt = torch.cat([REC[l]["grad"][:, t] for l in range(NL)], 0)  # [R, HV, V]
        if meas and IDEAL[0]:  # diagnostic lg (exact SVD, slow): only with --ideal 1
            Uf, sf, Vh = torch.linalg.svd(S.reshape(RH, V, Kd))
            qf = qt.reshape(RH, Kd)
            for j, kk in enumerate(ranks):
                ok = torch.einsum("nvr,nr,nrk,nk->nv", Uf[..., :kk], sf[:, :kk], Vh[:, :kk], qf).reshape(
                    R, HV, V
                )
                slg[:, :, j] += (gt * (ok - o)).sum(-1).double().view(NL, b, HV).square().sum(1)
        for j, kk in enumerate(ranks):
            _DEC[kk, R].layer(0, cache[kk], idx, qkv[:, t], a_in[:, t], b_in[:, t], z, z, out)
            if meas:
                _e = (gt * (out.view(R, HV, V) - o)).sum(-1).double().view(NL, b, HV).square()
                s16[:, :, j] += _e.sum(1)
                PS[0][..., j] += _e
        if meas:
            nmeas += b
    for l in range(NL):
        rec_err[l] = max(rec_err[l], float(err[l]))
    return nmeas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--calib", default="pile")
    ap.add_argument("--ranks", default="1,2,4,8,15")
    ap.add_argument("--engine", default="kernel", choices=["kernel", "torch"])
    ap.add_argument("--ideal", type=int, default=0)
    a = ap.parse_args()
    ranks = [int(x) for x in a.ranks.split(",")]
    IDEAL[0] = bool(a.ideal)
    import transformers
    from transformers import AutoTokenizer
    from ha_lossgrad import calib_tokens

    M = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    for name in [n for n in dir(M) if "chunk_gated_delta_rule" in n and callable(getattr(M, n))]:
        setattr(M, name, wrap_core(getattr(M, name)))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = M.Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gdn = sorted(
        [m for m in model.modules() if hasattr(m, "A_log") and hasattr(m, "in_proj_qkv")],
        key=lambda m: m.layer_idx,
    )
    for o, m in enumerate(gdn):
        for an in [x for x in vars(m) if "chunk_gated_delta_rule" in x]:
            setattr(m, an, wrap_core(getattr(m, an)))
        m.register_forward_pre_hook(lambda mod, inp, o=o: CUR.__setitem__(0, o))
    model.get_input_embeddings().register_forward_hook(lambda m, i, out: out.requires_grad_(True))
    NL, HV, V, Kd = len(gdn), gdn[0].num_v_heads, gdn[0].head_v_dim, gdn[0].head_k_dim
    s16 = torch.zeros(NL, HV, len(ranks), dtype=torch.float64, device=dev)
    slg = torch.zeros_like(s16)
    gsq = torch.zeros(NL, HV, dtype=torch.float64)
    rec_err = [0.0] * NL
    X = calib_tokens(tok, a.seqs, a.seqlen, "train", a.calib)
    print(
        f"[QLG16] transformers {transformers.__version__} | {a.seqs} x {a.seqlen} (warmup {a.warmup}, every {a.every}) calib={a.calib} | "
        f"GDN L{NL} HV{HV} HK{gdn[0].num_k_heads} V{V} K{Kd} | ranks {ranks} | batch {a.batch} | engine {a.engine}",
        flush=True,
    )
    nll_sum, ntok, count, t0 = 0.0, 0, 0, time.time()
    PSL = []
    SEQ = []
    for i in range(0, a.seqs, a.batch):
        x = X[i : i + a.batch].to(dev)
        REC.clear()
        with torch.enable_grad():
            if os.environ.get("QCHUNK", "1") == "1":
                from torch.utils.checkpoint import checkpoint

                lg = model.model(input_ids=x[:, :-1], use_cache=False).last_hidden_state
                yy = x[:, 1:]
                loss = 0
                ce = lambda h_, y_: F.cross_entropy(
                    model.lm_head(h_).float().flatten(0, 1), y_.flatten(), reduction="sum"
                )
                for s0 in range(0, lg.shape[1], 1024):
                    loss = loss + checkpoint(
                        ce, lg[:, s0 : s0 + 1024], yy[:, s0 : s0 + 1024], use_reentrant=False
                    )
            else:
                lg = model(input_ids=x[:, :-1], use_cache=False).logits
                loss = F.cross_entropy(lg.flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum")
            assert torch.isfinite(loss), "loss NaN"
            loss.backward()
        del lg
        CUR[0] = None
        assert len(REC) == NL and all(
            "grad" in r for r in REC.values()
        ), f"captured {len(REC)}/{NL} GDN layers"
        for l in range(NL):
            gsq[l] += REC[l]["grad"].square().sum((0, 1, 3)).double().cpu()
        prev = s16.sum((0, 1)).clone()
        count += (engine_pass_kernel if a.engine == "kernel" else engine_pass)(
            NL, ranks, a.warmup, a.every, s16, slg, rec_err
        )
        if PS[0] is not None:
            PSL.append(PS[0].permute(1, 0, 2, 3).cpu().numpy())
            PS[0] = None
        SEQ.append((s16.sum((0, 1)) - prev).tolist())
        nll_sum += loss.item()
        ntok += x[:, 1:].numel()
        REC.clear()
        torch.cuda.empty_cache()
        print(
            f"  [QLG16] {min(i + a.batch, a.seqs)}/{a.seqs} nll {nll_sum / ntok:.4f} | recurrence max rel. error "
            f"{max(rec_err):.2e} | {time.time() - t0:.0f}s",
            flush=True,
        )
    lg16 = np.full((NL, HV, V + 1), np.nan)
    lgi = np.full((NL, HV, V + 1), np.nan)
    for j, kk in enumerate(ranks):
        lg16[:, :, kk] = s16[:, :, j].cpu().numpy()
        if IDEAL[0] or a.engine == "torch":
            lgi[:, :, kk] = slg[:, :, j].cpu().numpy()
    np.savez(
        a.out,
        lg=lgi,
        lg16=lg16,
        ranks16=np.array(ranks),
        count=count,
        gsq=gsq.numpy(),
        ranks=np.arange(V + 1),
        P=V,
        N=Kd,
        H=HV,
        rec_err=np.array(rec_err, dtype=np.float32),
        nll=nll_sum / ntok,
    )
    print("[QLG16] rank | ideal lg | execution-condition lg16 | lg16/lg")
    for j, kk in enumerate(ranks):
        si, sf = slg[:, :, j].sum().item() / count, s16[:, :, j].sum().item() / count
        print(
            f"[QLG16]  {kk:>2}  | {si:.4e} | {sf:.4e} | {sf / si if si > 0 else float('nan'):7.2f}",
            flush=True,
        )
    if len(SEQ) > 1:  # per-sequence cap decision (the cap-selection rule)
        print("[CAPSEL] per-sequence fp16 change (% vs previous rank, + = blow-up)")
        nbad = []
        for j in range(1, len(ranks)):
            ch = [100 * (q[j] / q[j - 1] - 1) for q in SEQ]
            nb = sum(x >= 0 for x in ch)
            nbad.append(nb)
            print(
                f"[CAPSEL]  {ranks[j]:>2}  | unstable sequences {nb}/{len(ch)} | "
                + " ".join(f"{x:+.0f}" for x in ch),
                flush=True,
            )
        cap = ranks[-1]
        for j in range(1, len(ranks)):
            if nbad[j - 1] > 0:
                cap = ranks[j - 1]
                break
        print(
            f"[CAPSEL-DONE] cap = {cap} (the largest rank at which the fp16 loss error keeps decreasing on every sequence)",
            flush=True,
        )
    if PSL:
        np.savez(
            a.out[:-4] + "_seq.npz", s=np.concatenate(PSL, 0), ranks=np.array(ranks), count=count, seqs=a.seqs
        )
        print(f"[QLG16] per-sequence scores saved to {a.out[:-4]}_seq.npz", flush=True)
    print(f"[QLG16-DONE] {a.out} | count {count} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
