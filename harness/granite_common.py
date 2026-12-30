"""Shared harness: model loading and the per-token state update of each method.

env: MODEL, GL (layers per group), OVERLAP, SWEEPS, FACT_DTYPE, DENSE_FP16
"""

import nemotron_dtfix  # dt lower bound in the transformers prefill
import os, sys, math, inspect
import torch, torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
import readout_k1 as RK1, rank4_check as R4

CGS2 = os.environ.get("CGS2", "0") == "1"
if CGS2:
    import trunc_k123 as _TK, cgs2_kernels as _CK

    _orig = {nm: getattr(_TK, nm) for nm in ("_k1", "_k3")}
    _orig["_readout_k1"] = RK1._readout_k1
    _hit = []
    for _m in (RK1, R4, _TK):
        for _nm in _orig:
            if hasattr(_m, _nm):
                setattr(_m, _nm, getattr(_CK, _nm))
                _hit.append(f"{_m.__name__}.{_nm}")
    for _cls in (_TK.TruncK123, R4.TruncK123K):
        for _a, _v in list(vars(_cls).items()):
            for _nm, _o in _orig.items():
                if _v is _o:
                    setattr(_cls, _a, getattr(_CK, _nm))
                    _hit.append(f"{_cls.__name__}.{_a}")
    print(f"[CGS2] kernels replaced: {_hit}", flush=True)

P, N, H = 64, 128, 64
PE = 64  # P used by the engine (zero-padded to a power of two)
GL = int(os.environ.get("GL", "6"))
USE_GRAPH = os.environ.get("GRAPH", "1") == "1"
OVERLAP = os.environ.get("OVERLAP", "1") == "1"
SWEEPS = int(os.environ.get("SWEEPS", "6"))
FDT = getattr(torch, os.environ.get("FACT_DTYPE", "float16"))
SDT = getattr(torch, os.environ.get("S_DTYPE", os.environ.get("FACT_DTYPE", "float16")))
DENSE_FP16 = os.environ.get("DENSE_FP16", "1") == "1"
MODEL = os.environ.get("MODEL", "ibm-granite/granite-4.0-h-micro-base")
dev = "cuda"


class RankEngine:
    def __init__(self, k, BH, L):
        self.k, self.BH, self.L = k, BH, L
        self.G = math.ceil(L / GL)
        self.nl = [min(GL, L - g * GL) for g in range(self.G)]
        self.U, self.S, self.V, self.Pb, self.Qb, self.T = [], [], [], [], [], []
        for g in range(self.G):
            Mg = self.nl[g] * BH
            self.U.append(torch.zeros(Mg, k, PE, device=dev, dtype=FDT))
            self.S.append(torch.zeros(Mg, k, device=dev, dtype=SDT))
            self.V.append(torch.zeros(Mg, k, N, device=dev, dtype=FDT))
            self.Pb.append(torch.zeros(Mg, PE, device=dev, dtype=torch.float32))
            self.Qb.append(torch.zeros(Mg, N, device=dev, dtype=torch.float32))
            self.T.append(R4.TruncK123K(Mg, k=k, P=PE, N=N, sweeps=SWEEPS))
        self.side = torch.cuda.Stream()
        self.ev_in = [torch.cuda.Event() for _ in range(self.G)]
        self.ev_done = [torch.cuda.Event() for _ in range(self.G)]
        self.pending = [False] * self.G
        self.graphs = [None] * self.G
        self.R = int(os.environ.get("REORTHO", "0"))
        self.cnt = [0] * self.G
        for g in range(self.G):  # warmup (values are overwritten at the handoff)
            self.U[g].normal_(0, 0.1)
            self.S[g].fill_(1)
            self.V[g].normal_(0, 0.1)
            self.Pb[g].normal_()
            self.Qb[g].normal_()
            c = torch.randn(BH, N, device=dev)
            d = torch.ones(BH, device=dev)
            for s in range(self.nl[g]):
                sl = slice(s * BH, (s + 1) * BH)
                RK1.readout_k1(
                    self.U[g][sl],
                    self.S[g][sl],
                    self.V[g][sl],
                    c,
                    self.Pb[g][sl],
                    self.Qb[g][sl],
                    d,
                    self.T[g],
                    s * BH,
                    num_warps=1,
                )
            RK1.trunc_k23(self.T[g], self.U[g], self.S[g], self.V[g], self.Pb[g], self.Qb[g])
        torch.cuda.synchronize()
        if USE_GRAPH:
            for g in range(self.G):
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    RK1.trunc_k23(self.T[g], self.U[g], self.S[g], self.V[g], self.Pb[g], self.Qb[g])
                self.graphs[g] = gr
            torch.cuda.synchronize()

    def sync(self):
        torch.cuda.synchronize()
        self.pending = [False] * self.G

    def set_state(self, l, U, S, V):
        g, s = divmod(l, GL)
        sl = slice(s * self.BH, (s + 1) * self.BH)
        self.U[g][sl].copy_(U)
        self.S[g][sl].copy_(S)
        self.V[g][sl].copy_(V)

    def _trunc(self, g):
        if USE_GRAPH:
            self.graphs[g].replay()
        else:
            RK1.trunc_k23(self.T[g], self.U[g], self.S[g], self.V[g], self.Pb[g], self.Qb[g])

    def _reortho(self, g):
        # U = Qu Ru, V = Qv Rv, then SVD of Ru diag(S) Rv^T
        U = self.U[g].float().transpose(1, 2)
        V = self.V[g].float().transpose(1, 2)
        S = self.S[g].float()
        Qu, Ru = torch.linalg.qr(U)
        Qv, Rv = torch.linalg.qr(V)
        A, sv, Bh = torch.linalg.svd((Ru * S[:, None, :]) @ Rv.transpose(1, 2))
        self.U[g].copy_((Qu @ A).transpose(1, 2))
        self.V[g].copy_((Qv @ Bh.transpose(1, 2)).transpose(1, 2))
        self.S[g].copy_(sv)

    def step_layer(self, l, p, q, c, d):
        g, s = divmod(l, GL)
        sl = slice(s * self.BH, (s + 1) * self.BH)
        main = torch.cuda.current_stream()
        if s == 0 and self.pending[g]:
            main.wait_event(self.ev_done[g])
            self.pending[g] = False
        self.Pb[g][sl].copy_(p)
        self.Qb[g][sl].copy_(q)
        y = RK1.readout_k1(
            self.U[g][sl],
            self.S[g][sl],
            self.V[g][sl],
            c,
            self.Pb[g][sl],
            self.Qb[g][sl],
            d,
            self.T[g],
            s * self.BH,
            num_warps=1,
        )
        if s == self.nl[g] - 1:
            self.cnt[g] += 1
            re = self.R > 0 and self.cnt[g] % self.R == 0
            if OVERLAP:
                self.ev_in[g].record(main)
                self.side.wait_event(self.ev_in[g])
                with torch.cuda.stream(self.side):
                    self._trunc(g)
                    if re:
                        self._reortho(g)
                    self.ev_done[g].record(self.side)
                self.pending[g] = True
            else:
                self._trunc(g)
                if re:
                    self._reortho(g)
        return y


def handoff(state, k):
    b, h = state.shape[:2]
    if state.shape[-2] < PE:
        state = F.pad(state, (0, 0, 0, PE - state.shape[-2]))
    U, S, Vh = torch.linalg.svd(state.detach().double().cpu(), full_matrices=False)
    return (
        U[..., :k].transpose(-1, -2).reshape(b * h, k, PE).to(dev, FDT),
        S[..., :k].reshape(b * h, k).to(dev, SDT),
        Vh[..., :k, :].reshape(b * h, k, N).to(dev, FDT),
    )


def rank_gs(U, S, V, p, q, c, d, k, passes):
    Uc, Vc, Sf = U.float().transpose(1, 2), V.float().transpose(1, 2), S.float()
    vc = torch.einsum("mnk,mn->mk", Vc, c)
    y = torch.einsum("mpk,mk->mp", Uc, d[:, None] * Sf * vc) + p * (q * c).sum(-1, keepdim=True)

    def gs(Q, x):
        a = torch.einsum("mpk,mp->mk", Q, x)
        r = x - torch.einsum("mpk,mk->mp", Q, a)
        if passes == 2:
            a2 = torch.einsum("mpk,mp->mk", Q, r)
            r = r - torch.einsum("mpk,mk->mp", Q, a2)
            a = a + a2
        rho = r.norm(dim=1)
        e = torch.where(rho[:, None] > 1e-30, r / rho.clamp_min(1e-30)[:, None], torch.zeros_like(r))
        return a, rho, e

    a, rho, eu = gs(Uc, p)
    b_, xi, ev = gs(Vc, q)
    K = torch.zeros(U.shape[0], k + 1, k + 1, device=U.device)
    K[:, :k, :k] = torch.diag_embed(d[:, None] * Sf) + a[:, :, None] * b_[:, None, :]
    K[:, :k, k] = a * xi[:, None]
    K[:, k, :k] = rho[:, None] * b_
    K[:, k, k] = rho * xi
    Uk, Sk, Vhk = torch.linalg.svd(K)
    Un = torch.cat([Uc, eu[..., None]], -1) @ Uk[..., :k]
    Vn = torch.cat([Vc, ev[..., None]], -1) @ Vhk.transpose(-1, -2)[..., :k]
    nu, nv = Un.norm(dim=1).clamp_min(1e-30), Vn.norm(dim=1).clamp_min(1e-30)
    return (
        y,
        (Un / nu[:, None, :]).transpose(1, 2).contiguous(),
        (Sk[..., :k] * nu * nv).contiguous(),
        (Vn / nv[:, None, :]).transpose(1, 2).contiguous(),
    )


def parse_method(m):
    if m.startswith("hr:"):
        import hr_engine as _HE

        return "hr", _HE.avg_rank(m)
    if m.startswith("rank"):
        return "rank", int(m[4:])
    if m.startswith("gs1"):
        return "gs1", int(m[3:])
    if m.startswith("gs2"):
        return "gs2", int(m[3:])
    assert m == "dense", m
    return "dense", 0


class Granite:
    def __init__(self, name=None):
        import importlib
        from transformers import AutoConfig

        _mt = AutoConfig.from_pretrained(name or MODEL, trust_remote_code=False).model_type
        M = importlib.import_module(f"transformers.models.{_mt}.modeling_{_mt}")
        import mamba_ssm.ops.triton.selective_state_update as SSU
        import mamba_ssm.ops.triton.ssd_combined as SSD
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name or MODEL
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = (
            AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.bfloat16, trust_remote_code=False)
            .cuda()
            .eval()
        )
        self.NL = sum(1 for m in self.model.modules() if hasattr(m, "A_log"))
        assert self.NL > 0, "no Mamba layers"
        global P, N, H, PE
        _m0 = next(m for m in self.model.modules() if hasattr(m, "A_log"))
        P, N, H = _m0.head_dim, _m0.ssm_state_size, _m0.num_heads
        PE = 1 << (P - 1).bit_length()
        self._ssu_k = SSU.selective_state_update
        self._ssu_params = inspect.signature(SSU.selective_state_update).parameters
        M.mamba2_chunk_scan = SSD.mamba_chunk_scan_combined
        M.mamba2_selective_state_update = self._ssu
        self.mode, self.k, self.eng = "dense", 0, None
        self.layer_of, self.fact = {}, {}
        print(
            f"[GRANITE] {self.name} | Mamba {self.NL} (H{H} P{P}->PE{PE} N{N}) | GL={GL} graph={USE_GRAPH} overlap={OVERLAP} "
            f"sweeps={SWEEPS} UV={FDT} S={SDT} dense_fp16={DENSE_FP16} reortho={os.environ.get('REORTHO', '0')} cgs2={CGS2}",
            flush=True,
        )

    def set_method(self, m, batch):
        if self.eng is not None:
            self.eng.sync()
            self.eng = None
            torch.cuda.empty_cache()
        self.mode, self.k = parse_method(m)
        if self.mode == "rank":
            self.eng = RankEngine(self.k, batch * H, self.NL)
        import hr_engine as _HE

        _HE.uninstall(self)
        if self.mode == "hr":
            _HE.install(self, m, batch)
        print(f"[METHOD] {m} -> mode={self.mode} k={self.k}", flush=True)

    def begin(self):
        if self.eng is not None:
            self.eng.sync()
        if getattr(self, "hrs", None) is not None:
            self.hrs.sync()
        self.layer_of.clear()
        self.fact.clear()

    def end(self):
        if self.eng is not None:
            self.eng.sync()
        if getattr(self, "hrs", None) is not None:
            self.hrs.sync()

    def _ssu(self, *a, **kw):
        if self.mode == "dense":
            st = a[0] if a else kw["state"]
            if DENSE_FP16:
                st.copy_(st.to(torch.float16))
            out = self._ssu_k(*a, **{k: v for k, v in kw.items() if k in self._ssu_params})
            if DENSE_FP16:
                st.copy_(st.to(torch.float16))
            return out
        return self._ref(*a, **kw)

    def _ref(self, state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, **kw):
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
        BH = b * h
        pp, qq = F.pad(pv.reshape(BH, P), (0, PE - P)).contiguous(), Bh.reshape(BH, N).contiguous()
        cc, dd = Ch.reshape(BH, N).contiguous(), d.reshape(BH).contiguous()
        if self.mode in ("gs1", "gs2"):
            if l not in self.fact:
                self.fact[l] = handoff(state, self.k)
            y, Un, Sn, Vn = rank_gs(*self.fact[l], pp, qq, cc, dd, self.k, 2 if self.mode == "gs2" else 1)
            self.fact[l] = (Un.to(FDT), Sn.to(SDT), Vn.to(FDT))
            y = y[:, :P].reshape(b, h, P)
        else:
            if l not in self.fact:
                self.eng.set_state(l, *handoff(state, self.k))
                self.fact[l] = True
            y = self.eng.step_layer(l, pp, qq, cc, dd)[:, :P].reshape(b, h, P)
        if D is not None:
            Df = D.float()
            Df = Df[:, None] if Df.dim() == 1 else Df
            y = y + x.float() * Df
        if z is not None:
            y = y * F.silu(z.float())
        return y.to(x.dtype)

    @torch.no_grad()
    def prefill(self, ids):
        import inspect

        if not hasattr(self, "_fwd_params"):
            self._fwd_params = set(inspect.signature(self.model.forward).parameters)
        kw = {"logits_to_keep": 1} if "logits_to_keep" in self._fwd_params else {}
        out = self.model(ids, use_cache=True, **kw)
        pkv = getattr(out, "past_key_values", None)
        if pkv is None:
            pkv = getattr(out, "cache_params", None)  # pure Mamba2 (HF): the cache is called cache_params
        return out.logits[:, -1].float(), pkv

    @torch.no_grad()
    def step(self, ids, pkv, pos):
        kw = (
            {"logits_to_keep": 1}
            if "logits_to_keep" in getattr(self, "_fwd_params", {"logits_to_keep"})
            else {}
        )
        ck = "cache_params" if "cache_params" in getattr(self, "_fwd_params", ()) else "past_key_values"
        o = self.model(ids, use_cache=True, cache_position=torch.tensor([pos], device=dev), **{ck: pkv}, **kw)
        return o.logits[:, -1].float()


def load_tokens(tok, name, need=0):
    from datasets import load_dataset

    if name == "wiki":
        text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    else:
        ds = load_dataset(
            "allenai/c4",
            data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
            split="validation",
        )
        parts, tot = [], 0
        for doc in ds["text"]:
            parts.append(doc)
            tot += len(doc) // 3
            if tot > need * 1.5:
                break
        text = "\n\n".join(parts)
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]


# backbone W/KV fake quant (WQ, KVQ env; off by default)
_granite_init_orig = Granite.__init__


def _granite_init_q(self, *a, **k):
    _granite_init_orig(self, *a, **k)
    import quant_backbone as QB

    QB.apply(self.model)


Granite.__init__ = _granite_init_q

import handoff_safe  # falls back to eigh when the handoff SVD fails to converge
