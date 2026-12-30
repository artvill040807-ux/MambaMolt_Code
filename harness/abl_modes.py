"""Ablation variants of Table 4.

per{k}_{T}: rank k, basis updated every T tokens. fix{k}: fixed basis with the memory of rank k.
"""

import os, re
import torch, torch.nn.functional as F
import granite_common as GC
from ablation_variants import PeriodicLowRank, FixedBasis, matched_fixed_rank

_orig_parse = GC.parse_method


def parse_method(m):
    r = re.fullmatch(r"pern?(\d+)_(\d+)", m)
    if r:
        return "per", int(r.group(1))
    r = re.fullmatch(r"fix(\d+)", m)
    if r:
        return "fix", int(r.group(1))
    return _orig_parse(m)


GC.parse_method = parse_method

_orig_set = GC.Granite.set_method


def set_method(self, m, batch):
    _orig_set(self, m, batch)
    if self.mode == "per":
        self.abl_T = int(m.split("_")[1])
        self.abl_renorm = m.startswith("pern")
        print(
            f"[ABL] periodic: rank {self.k}, refresh every {self.abl_T} step(s), store {GC.FDT}, renorm {self.abl_renorm}",
            flush=True,
        )
    elif self.mode == "fix":
        o = torch.load(os.path.expanduser(os.environ["FIX_BASIS"]), weights_only=False)
        bas = o["basis"]  # [L, H, N, RMAX]
        r = matched_fixed_rank(self.k, GC.P, GC.N)
        assert bas.shape[:3] == (
            self.NL,
            GC.H,
            GC.N,
        ), f"basis {tuple(bas.shape)} vs model ({self.NL},{GC.H},{GC.N})"
        assert bas.shape[3] >= r, f"basis rank {bas.shape[3]} < needed {r}"
        self.abl_basis = bas[..., :r].float().to(GC.dev)
        print(
            f"[ABL] fixed basis: matched rank {r} (= {self.k}*(P+N+1)/P, P{GC.P} N{GC.N}), "
            f"per-request {GC.P * r} vs rank-{self.k} {self.k * (GC.P + GC.N + 1)} elements/head",
            flush=True,
        )


GC.Granite.set_method = set_method

_orig_ref = GC.Granite._ref


def _ref(self, state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, **kw):
    if self.mode not in ("per", "fix"):
        return _orig_ref(
            self, state, x, dt, A, B, C, D=D, z=z, dt_bias=dt_bias, dt_softplus=dt_softplus, **kw
        )
    b, h, p = x.shape
    dtf = dt.float()
    if dt_bias is not None:
        dtf = dtf + dt_bias.float()
    if dt_softplus:
        dtf = F.softplus(dtf)
    dth = dtf[..., 0] if dtf.dim() == 3 else dtf
    d = torch.exp(dth * A.float().reshape(h, -1)[:, 0])
    g = B.shape[1]
    Bh = B.float().repeat_interleave(h // g, dim=1)
    Ch = C.float().repeat_interleave(h // g, dim=1)
    pv = x.float() * dth[..., None]
    key = state.data_ptr()
    if key not in self.layer_of:
        self.layer_of[key] = len(self.layer_of)
    l = self.layer_of[key]
    if self.mode == "per":
        if l not in self.fact:
            e = PeriodicLowRank(self.k, self.abl_T, store_dtype=GC.FDT, renorm=self.abl_renorm)
            e.init_from_dense(state.float())
            self.fact[l] = e
        y = self.fact[l].step(d, pv, Bh, Ch)
    else:
        if l not in self.fact:
            e = FixedBasis(self.abl_basis[l], post=os.environ.get("POST_READOUT") == "1")
            e.init_from_dense(state.float())
            e.Z = e.Z.to(GC.FDT).float()
            self.fact[l] = e
        e = self.fact[l]
        y = e.step(d, pv, Bh, Ch)
        e.Z = e.Z.to(GC.FDT).float()
    if D is not None:
        Df = D.float()
        Df = Df[:, None] if Df.dim() == 1 else Df
        y = y + x.float() * Df
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(x.dtype)


GC.Granite._ref = _ref

_LIM = int(os.environ.get("PILOT_CHUNKS", "0"))
if _LIM:
    _orig_lt = GC.load_tokens

    def load_tokens(tok, name, need=0):
        return _orig_lt(tok, name, need)[: _LIM * int(os.environ.get("PILOT_SEQLEN", "2048"))]

    GC.load_tokens = load_tokens
    print(f"[ABL] pilot: first {_LIM} chunks", flush=True)

if os.environ.get("POST_READOUT") == "1":
    assert (
        GC.GL == 1 and not GC.OVERLAP and os.environ.get("HR_FUSED", "0") != "1"
    ), "POST_READOUT only with GL=1 OVERLAP=0 HR_FUSED=0"
    _orig_sl = GC.RankEngine.step_layer

    def _post_step_layer(self, l, p, q, c, d):
        _orig_sl(self, l, p, q, c, d)  # readout + truncation (GL=1, so it finishes in this layer)
        g, s = divmod(l, GC.GL)
        sl = slice(s * self.BH, (s + 1) * self.BH)
        U, S, V = self.U[g][sl].float(), self.S[g][sl].float(), self.V[g][sl].float()
        vc = torch.einsum("mkn,mn->mk", V, c.float())
        return torch.einsum("mkp,mk->mp", U, S * vc)  # output read from the truncated state

    GC.RankEngine.step_layer = _post_step_layer
    print("[ABL] POST_READOUT: output read from the truncated state", flush=True)
