# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# _molt_forward and _finish are adapted from flash-linear-attention 0.6.0 (fla/layers/gated_deltanet.py) and modified:
# decoding uses MambaMolt's low-rank factors. See THIRD_PARTY.md.
"""PyTorch reference of MambaMolt with a uniform rank for FLA GatedDeltaNet layers.

Rank 0 runs the original dense layer, rank -1 the exact recurrence.
"""

import os, torch, torch.nn.functional as F
from einops import rearrange
import fla.layers.gated_deltanet as GL
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

CFG = {"rank": 0, "decode_only": True}
GSTOL = float(os.environ.get("GSTOL", str(2**-19)))
FDT = torch.float16
_orig_forward = GL.GatedDeltaNet.forward


def reset(model):
    for mod in model.modules():
        if isinstance(mod, GL.GatedDeltaNet):
            mod._molt = None


def _l2n(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _gates(self, h):
    g = -self.A_log.float().exp() * F.softplus(self.a_proj(h).float() + self.dt_bias.float())
    beta = self.b_proj(h).float().sigmoid()
    if getattr(self, "allow_neg_eigval", False):
        beta = beta * 2
    return g, beta


def _handoff(S, r):
    S = S.reshape(-1, S.shape[-2], S.shape[-1]).float()
    Uf, sf, Vh = torch.linalg.svd(S, full_matrices=False)
    return Uf[..., :r].mT.contiguous().to(FDT), sf[:, :r].contiguous().to(FDT), Vh[:, :r].contiguous().to(FDT)


def _step(U, s, W, qf, kf, vf, a1, b1):
    e = torch.einsum
    Sk = e("nrv,nr->nv", U, s * e("nrk,nk->nr", W, kf))
    u = b1[:, None] * (vf - a1[:, None] * Sk)
    o = a1[:, None] * e("nrv,nr->nv", U, s * e("nrk,nk->nr", W, qf)) + u * (kf * qf).sum(-1, keepdim=True)
    ap = e("nrv,nv->nr", U, u)
    rp = u - e("nr,nrv->nv", ap, U)
    aq = e("nrk,nk->nr", W, kf)
    rq = kf - e("nr,nrk->nk", aq, W)
    a2 = e("nrv,nv->nr", U, rp)
    rp = rp - e("nr,nrv->nv", a2, U)
    ap = ap + a2
    b2 = e("nrk,nk->nr", W, rq)
    rq = rq - e("nr,nrk->nk", b2, W)
    aq = aq + b2
    bp = rp.norm(dim=-1)
    ep = rp / bp.clamp_min(1e-30)[:, None]
    bq = rq.norm(dim=-1)
    eq = rq / bq.clamp_min(1e-30)[:, None]
    kp = bp > GSTOL * u.norm(dim=-1)
    kq = bq > GSTOL * kf.norm(dim=-1)
    bp = bp * kp
    ep = ep * kp[:, None]
    bq = bq * kq
    eq = eq * kq[:, None]
    A_ = torch.cat([ap, bp[:, None]], 1)
    B_ = torch.cat([aq, bq[:, None]], 1)
    C = torch.diag_embed(F.pad(a1[:, None] * s, (0, 1))) + A_[:, :, None] * B_[:, None, :]
    Uc, sc, Vch = torch.linalg.svd(C)
    r = s.shape[1]
    Un = e("nac,nav->ncv", Uc, torch.cat([U, ep[:, None]], 1))[:, :r]
    Wn = e("nca,nak->nck", Vch, torch.cat([W, eq[:, None]], 1))[:, :r]
    nu, nw = Un.norm(dim=-1).clamp_min(1e-30), Wn.norm(dim=-1).clamp_min(1e-30)
    return o, Un / nu[..., None], sc[:, :r] * nu * nw, Wn / nw[..., None]


def _core(q, k, v, g, beta, st, r):
    b, T, H, K = k.shape
    V = v.shape[-1]
    n = b * H
    nt = lambda x: x.permute(0, 2, 1, *range(3, x.dim())).reshape(n, T, *x.shape[3:])
    qs, ks, vs, als, bes = nt(q), nt(k), nt(v), nt(g.exp()), nt(beta)
    o = torch.empty(n, T, V, device=q.device)
    if r < 0:
        S = torch.zeros(n, V, K, device=q.device)
        for t in range(T):
            a1, b1 = als[:, t], bes[:, t]
            u = b1[:, None] * (vs[:, t] - a1[:, None] * torch.einsum("nvk,nk->nv", S, ks[:, t]))
            S = a1[:, None, None] * S + u[:, :, None] * ks[:, t, None, :]
            o[:, t] = torch.einsum("nvk,nk->nv", S, qs[:, t])
        return o.view(b, H, T, V).permute(0, 2, 1, 3), None
    t0 = 0
    if st is None:
        S0 = (bes[:, 0, None] * vs[:, 0])[:, :, None] * ks[:, 0, None, :]
        o[:, 0] = torch.einsum("nvk,nk->nv", S0, qs[:, 0])
        U, s, W = _handoff(S0, r)
        t0 = 1
    else:
        U, s, W = st["U"], st["s"], st["W"]
    for t in range(t0, T):
        ot, U, s, W = _step(
            U.float(), s.float(), W.float(), qs[:, t], ks[:, t], vs[:, t], als[:, t], bes[:, t]
        )
        o[:, t] = ot
        U, s, W = U.to(FDT), s.to(FDT), W.to(FDT)
    return o.view(b, H, T, V).permute(0, 2, 1, 3), (U, s, W)


def _finish(self, o, h):
    o = o.to(h.dtype)
    if self.use_gate:
        o = self.o_norm(o, rearrange(self.g_proj(h), "... (h d) -> ... h d", d=self.head_v_dim))
    else:
        o = self.o_norm(o)
    return self.o_proj(rearrange(o, "b t h d -> b t (h d)"))


def _molt_forward(
    self,
    hidden_states,
    attention_mask=None,
    past_key_values=None,
    use_cache=False,
    output_attentions=False,
    **kw,
):
    r = CFG["rank"]
    if r == 0:
        return _orig_forward(
            self,
            hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kw,
        )
    h = hidden_states
    st = getattr(self, "_molt", None)
    if st is None and not CFG["decode_only"]:  # RULER prefill: same chunk call as the FLA layer, exact
        q, cq = self.q_conv1d(x=self.q_proj(h), cache=None, output_final_state=True)
        k, ck = self.k_conv1d(x=self.k_proj(h), cache=None, output_final_state=True)
        v, cv = self.v_conv1d(x=self.v_proj(h), cache=None, output_final_state=True)
        q, k = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (q, k))
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)
        o, S = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=self.a_proj(h),
            beta=self.b_proj(h),
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=self.allow_neg_eigval,
            state_v_first=True,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        U, s, W = _handoff(S, r)
        self._molt = {"conv": (cq, ck, cv), "U": U, "s": s, "W": W}
        return _finish(self, o, h), None, past_key_values
    keep = st is not None
    conv = st["conv"] if keep else (None, None, None)
    q, cq = self.q_conv1d(x=self.q_proj(h), cache=conv[0], output_final_state=keep)
    k, ck = self.k_conv1d(x=self.k_proj(h), cache=conv[1], output_final_state=keep)
    v, cv = self.v_conv1d(x=self.v_proj(h), cache=conv[2], output_final_state=keep)
    q, k = (rearrange(x, "b t (h d) -> b t h d", d=self.head_k_dim).float() for x in (q, k))
    v = rearrange(v, "b t (h d) -> b t h d", d=self.head_v_dim).float()
    q = _l2n(q) * self.head_k_dim**-0.5
    k = _l2n(k)
    g, beta = _gates(self, h)
    o, fac = _core(q, k, v, g, beta, st, r)
    if keep:
        self._molt = {"conv": (cq, ck, cv), "U": fac[0], "s": fac[1], "W": fac[2]}
    return _finish(self, o, h), None, past_key_values


GL.GatedDeltaNet.forward = _molt_forward

if __name__ == "__main__":  # self-test on one layer, random input
    import sys
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda().eval()
    L = [x for x in m.modules() if isinstance(x, GL.GatedDeltaNet)]
    lay = L[3]
    print(
        f"[TEST] GDN layers {len(L)} | H {lay.num_heads} K {lay.head_k_dim} V {lay.head_v_dim} | neg_eig {lay.allow_neg_eigval} use_gate {lay.use_gate}"
    )
    torch.manual_seed(0)
    T, P = 96, 64
    h = torch.randn(2, T, m.config.hidden_size, device="cuda", dtype=torch.bfloat16)
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
    with torch.no_grad():
        CFG.update(rank=0)
        ref = lay(h)[0]
        CFG.update(rank=-1, decode_only=True)
        reset(m)
        ex = lay(h)[0]
        CFG.update(rank=lay.head_v_dim, decode_only=True)
        reset(m)
        fr = lay(h)[0]
        CFG.update(rank=lay.head_v_dim, decode_only=False)
        reset(m)
        pre = lay(h[:, :P])[0]
        dec = torch.cat([lay(h[:, t : t + 1])[0] for t in range(P, T)], 1)
        CFG.update(rank=8, decode_only=True)
        reset(m)
        r8 = lay(h)[0]
    print(f"[TEST] 1 exact torch vs FLA kernel         : {rel(ex, ref):.2e}  (expect < 2e-2, bf16)")
    print(f"[TEST] 2 full-rank incremental vs exact    : {rel(fr, ex):.2e}  (expect < 2e-2)")
    print(
        f"[TEST] 3 prefill(FLA)+decode vs exact      : prefill {rel(pre, ex[:, :P]):.2e} | decode {rel(dec, ex[:, P:]):.2e}  (expect < 2e-2)"
    )
    print(
        f"[TEST] 4 rank-8 finite                     : {bool(torch.isfinite(r8).all())} | gap to exact {rel(r8, ex):.2e}"
    )
