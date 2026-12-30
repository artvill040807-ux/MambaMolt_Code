#!/usr/bin/env python3
"""HRC loss scores with the FP16 engine, so rounding and accumulated error are included."""

import argparse, os, time
import torch, torch.nn.functional as F
import ha_lossgrad as HL


class Collector16(HL.Collector):
    def __init__(self, *args, ranks=(1, 2, 4, 8, 15), **kw):
        super().__init__(*args, **kw)
        import granite_common as GC

        self.GC, self.ranks, self.kmax = GC, list(ranks), max(ranks)
        self.s16 = torch.zeros(self.NL, self.H, len(self.ranks), dtype=torch.float64, device=GC.dev)
        self.blow = torch.zeros(len(self.ranks), dtype=torch.float64, device=GC.dev)
        self.nmeas = 0
        self.eng, self.eb = None, None

    def _engines(self, b):
        if self.eb == b:
            return
        GC = self.GC
        if self.eng:
            for e in self.eng.values():
                e.sync()
        self.eng = None
        torch.cuda.empty_cache()
        old = (GC.FDT, GC.SDT)
        GC.FDT = GC.SDT = torch.float16  # actual execution conditions
        self.eng = {k: GC.RankEngine(k, b * self.H, self.NL) for k in self.ranks}
        GC.FDT, GC.SDT = old
        self.eb = b

    @torch.no_grad()
    def engine_pass(self):
        GC, NL = self.GC, self.NL
        b, T, h, p = self.rec[0]["x"].shape
        N = self.N
        BH = b * h
        self._engines(b)
        pre = []
        for l in range(NL):
            r = self.rec[l]
            dt = r["dt"].float() + (0 if r["dt_bias"] is None else r["dt_bias"].float())
            if r["softplus"]:
                dt = F.softplus(dt)
            lo, hi = r["limit"]
            if (lo, hi) != (0.0, float("inf")):
                dt = dt.clamp(lo, hi)
            pre.append((dt, torch.exp(dt * r["A"].float()), h // r["B"].shape[2]))
        S = [torch.zeros(b, h, p, N, device=GC.dev, dtype=torch.float32) for _ in range(NL)]
        ts = set(range(self.warmup, T, self.every))
        for t in range(T):
            meas = t in ts
            for l in range(NL):
                r = self.rec[l]
                dt, dA, rep = pre[l]
                Bh = r["B"][:, t].float().repeat_interleave(rep, dim=1)  # [b, h, N]
                Ch = r["C"][:, t].float().repeat_interleave(rep, dim=1)
                px = r["x"][:, t].float() * dt[:, t, :, None]  # [b, h, p]
                d = dA[:, t]  # [b, h]
                S[l] = d[..., None, None] * S[l] + px[..., None] * Bh[:, :, None, :]
                if t == 0:  # = the 1-token prefill of evaluation -> handoff
                    old = (GC.FDT, GC.SDT)
                    GC.FDT = GC.SDT = torch.float32
                    U, Sv, V = GC.handoff(S[l], self.kmax)
                    GC.FDT, GC.SDT = old
                    for k, e in self.eng.items():
                        e.set_state(l, U[:, :k].contiguous(), Sv[:, :k].contiguous(), V[:, :k].contiguous())
                    continue
                pp = F.pad(px.reshape(BH, p), (0, GC.PE - p)).contiguous()
                qq, cc, dd = (
                    Bh.reshape(BH, N).contiguous(),
                    Ch.reshape(BH, N).contiguous(),
                    d.reshape(BH).contiguous(),
                )
                ys = [self.eng[k].step_layer(l, pp, qq, cc, dd) for k in self.ranks]
                if meas:
                    o = torch.einsum("bhpn,bhn->bhp", S[l], Ch)
                    gt = self.grad[l][:, t].float()
                    on = o.square().sum(-1)
                    for j, y in enumerate(ys):
                        dy = y[:, :p].float().reshape(b, h, p) - o
                        _e = (gt * dy).sum(-1).double().square()
                        self.s16[l, :, j] += _e.sum(0)
                        if getattr(self, "ps", None) is None:
                            self.ps = torch.zeros(
                                self.NL,
                                _e.shape[0],
                                self.H,
                                len(self.ranks),
                                dtype=torch.float64,
                                device=_e.device,
                            )
                        self.ps[l, :, :, j] += _e
                        self.blow[j] += (dy.square().sum(-1) > 0.25 * on).sum()
            if meas:
                self.nmeas += b * h * NL
        for e in self.eng.values():
            e.sync()

    @torch.no_grad()
    def engine_pass_fast(self):
        """LG_FAST=1: layers batched together (each layer's input comes from the exact forward)"""
        GC, NL = self.GC, self.NL
        assert (
            len(self.rec) == NL and len(self.grad) == NL
        ), f"layer records {len(self.rec)}/{len(self.grad)} != {NL}"
        b, T, h, p = self.rec[0]["x"].shape
        N = self.N
        gsz = int(os.environ.get("LG_GROUP", "0")) or NL
        ts = set(range(self.warmup, T, self.every))
        if getattr(self, "ps", None) is None:
            self.ps = torch.zeros(NL, b, h, len(self.ranks), dtype=torch.float64, device=GC.dev)
        for l0 in range(0, NL, gsz):
            ls = list(range(l0, min(NL, l0 + gsz)))
            nl = len(ls)
            R = nl * b
            RH = R * h
            dts, dAs, reps = [], [], set()
            for l in ls:
                r = self.rec[l]
                dt = r["dt"].float() + (0 if r["dt_bias"] is None else r["dt_bias"].float())
                if r["softplus"]:
                    dt = F.softplus(dt)
                lo, hi = r["limit"]
                if (lo, hi) != (0.0, float("inf")):
                    dt = dt.clamp(lo, hi)
                dts.append(dt)
                dAs.append(torch.exp(dt * r["A"].float()))
                reps.add(h // r["B"].shape[2])
            assert len(reps) == 1, "the number of groups differs across layers"
            rep = reps.pop()
            dt = torch.cat(dts)
            dA = torch.cat(dAs)
            del dts, dAs
            cat = lambda key: torch.cat([self.rec[l][key] for l in ls])
            X, Bm, Cm, Y = cat("x"), cat("B"), cat("C"), cat("y")
            Gd = torch.cat([self.grad[l] for l in ls])
            Ds = [self.rec[l]["D"] for l in ls]
            Dv = (
                None
                if Ds[0] is None
                else torch.cat(
                    [(d.float()[:, None] if d.dim() == 1 else d.float())[None].expand(b, h, p) for d in Ds]
                )
            )
            if getattr(self, "engR", None) != RH:
                if self.eng:
                    for e in self.eng.values():
                        e.sync()
                self.eng = None
                torch.cuda.empty_cache()
                old = (GC.FDT, GC.SDT)
                GC.FDT = GC.SDT = torch.float16
                self.eng = {k: GC.RankEngine(k, RH, 1) for k in self.ranks}
                GC.FDT, GC.SDT = old
                self.engR = RH
                self.eb = None
            S = torch.zeros(R, h, p, N, device=GC.dev, dtype=torch.float32)
            err = torch.zeros(nl, device=GC.dev)
            for t in range(T):
                Bh = Bm[:, t].float().repeat_interleave(rep, dim=1)
                Ch = Cm[:, t].float().repeat_interleave(rep, dim=1)
                px = X[:, t].float() * dt[:, t, :, None]
                d = dA[:, t]
                S.mul_(d[..., None, None]).addcmul_(px[..., None], Bh[:, :, None, :])
                if t == 0:
                    old = (GC.FDT, GC.SDT)
                    GC.FDT = GC.SDT = torch.float32
                    U, Sg, V = GC.handoff(S, self.kmax)
                    GC.FDT, GC.SDT = old
                    for k, e in self.eng.items():
                        e.set_state(0, U[:, :k].contiguous(), Sg[:, :k].contiguous(), V[:, :k].contiguous())
                    continue
                pp = F.pad(px.reshape(RH, p), (0, GC.PE - p)).contiguous()
                qq, cc, dd = (
                    Bh.reshape(RH, N).contiguous(),
                    Ch.reshape(RH, N).contiguous(),
                    d.reshape(RH).contiguous(),
                )
                ys = [self.eng[k].step_layer(0, pp, qq, cc, dd) for k in self.ranks]
                if t % 64 == 0 or t == T - 1:  # reproduction check: exact recurrence vs model output
                    o = torch.einsum("bhpn,bhn->bhp", S, Ch)
                    ref = Y[:, t].float()
                    yt = o + (0 if Dv is None else X[:, t].float() * Dv)
                    err = torch.maximum(
                        err,
                        (yt - ref).reshape(nl, -1).norm(dim=1)
                        / ref.reshape(nl, -1).norm(dim=1).clamp_min(1e-30),
                    )
                if t in ts:
                    o = torch.einsum("bhpn,bhn->bhp", S, Ch)
                    gt = Gd[:, t].float()
                    on = o.square().sum(-1)
                    for j, y in enumerate(ys):
                        dy = y[:, :p].float().reshape(R, h, p) - o
                        e2 = (gt * dy).sum(-1).double().square().view(nl, b, h)
                        self.s16[l0 : l0 + nl, :, j] += e2.sum(1)
                        self.ps[l0 : l0 + nl, :, :, j] += e2
                        self.blow[j] += (dy.square().sum(-1) > 0.25 * on).sum()
            for i, l in enumerate(ls):
                self.rec_err[l] = max(self.rec_err[l].item(), float(err[i]))
            del S, X, Bm, Cm, Y, Gd, dt, dA
        self.nmeas += b * h * NL * len(ts)
        for e in self.eng.values():
            e.sync()

    @torch.no_grad()
    def engine_pass_serve(self):
        """LG_FAST=2: all layers in one batch, with the serving kernels as the rank-r path"""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
        LENG = os.environ.get("LG_ENG", "molt")  # hr: decoder of hr_dec.py
        if not getattr(self, "_leng_said", False):
            print(f"[LGENG] calibration engine = {LENG}", flush=True)
            self._leng_said = True
        if LENG == "hr":
            from hr_dec import HRTables, HRGroupDecoder
        else:
            from molt_group import MoltGroupDecoder
        GC, NL = self.GC, self.NL
        dev = GC.dev
        assert (
            len(self.rec) == NL and len(self.grad) == NL
        ), f"layer records {len(self.rec)}/{len(self.grad)} != {NL}"
        b, T, h, p = self.rec[0]["x"].shape
        N = self.N
        gsz = int(os.environ.get("LG_GROUP", "0")) or NL
        ts = set(range(self.warmup, T, self.every))
        if getattr(self, "ps", None) is None:
            self.ps = torch.zeros(NL, b, h, len(self.ranks), dtype=torch.float64, device=dev)
        if not hasattr(self, "_sdec"):
            self._sdec = {}
        z0 = torch.zeros(h, device=dev)
        m1 = -torch.ones(h, device=dev)
        for l0 in range(0, NL, gsz):
            ls = list(range(l0, min(NL, l0 + gsz)))
            nl = len(ls)
            R = nl * b
            RH = R * h
            DT, XS, DTE, DA, Gs = [], [], [], [], set()
            for l in ls:
                r = self.rec[l]
                dt = r["dt"].float() + (0 if r["dt_bias"] is None else r["dt_bias"].float())
                if r["softplus"]:
                    dt = F.softplus(dt)
                lo, hi = r["limit"]
                if (lo, hi) != (0.0, float("inf")):
                    dt = dt.clamp(lo, hi)
                nA = -r["A"].float()
                assert (nA > 0).all(), "head with A > 0"
                v = dt * nA  # [b, T, h] = -dt*A
                DT.append(torch.where(v > 20, v, torch.log(torch.expm1(v.clamp_min(1e-30)))))
                XS.append(r["x"].float() / nA[:, None])
                DTE.append(dt)
                DA.append(torch.exp(-v))
                Gs.add(r["B"].shape[2])
            assert len(Gs) == 1, "the number of groups differs across layers"
            NG = Gs.pop()
            rep = h // NG
            DT, XS, DTE, DA = torch.cat(DT), torch.cat(XS), torch.cat(DTE), torch.cat(DA)
            cat = lambda key: torch.cat([self.rec[l][key] for l in ls])
            X, Bm, Cm, Y = cat("x"), cat("B"), cat("C"), cat("y")
            Gd = torch.cat([self.grad[l] for l in ls])
            Ds = [self.rec[l]["D"] for l in ls]
            Dv = (
                None
                if Ds[0] is None
                else torch.cat(
                    [(d.float()[:, None] if d.dim() == 1 else d.float())[None].expand(b, h, p) for d in Ds]
                )
            )
            for k in self.ranks:
                if (k, R) not in self._sdec:
                    self._sdec[k, R] = (
                        HRGroupDecoder(
                            HRTables([[k] * h], H=h, P=p, N=N, dev=dev), R, G=1, overlap=False, NG=NG
                        )
                        if LENG == "hr"
                        else MoltGroupDecoder(R, 1, G=1, overlap=False, H=h, k=k, P=p, N=N, NG=NG)
                    )
            cache = {
                k: torch.zeros(R, h * k * (p + N + 1), device=dev, dtype=torch.float16) for k in self.ranks
            }
            outs = {k: torch.empty(R, h * p, device=dev, dtype=torch.float32) for k in self.ranks}
            idx = torch.arange(R, device=dev, dtype=torch.int32)
            S = torch.zeros(R, h, p, N, device=dev, dtype=torch.float32)
            err = torch.zeros(nl, device=dev)
            for t in range(T):
                Bt = Bm[:, t].reshape(R, -1).float().contiguous()
                Ct = Cm[:, t].reshape(R, -1).float().contiguous()
                Bh = Bt.view(R, NG, N).repeat_interleave(rep, dim=1)
                Ch = Ct.view(R, NG, N).repeat_interleave(rep, dim=1)
                px = X[:, t].float() * DTE[:, t, :, None]  # exact path: x * dt
                S.mul_(DA[:, t][..., None, None]).addcmul_(px[..., None], Bh[:, :, None, :])
                if t == 0:  # = the prefill of evaluation -> handoff (top-k, fp16)
                    Uf, sf, Vh = torch.linalg.svd(S.reshape(RH, p, N))
                    for k in self.ranks:
                        u_, w_ = h * k * p, h * k * N
                        c = cache[k]
                        c[:, :u_] = Uf[..., :k].mT.reshape(R, -1).half()
                        c[:, u_ : u_ + w_] = Vh[:, :k].reshape(R, -1).half()
                        c[:, u_ + w_ :] = sf[:, :k].reshape(R, -1).half()
                    del Uf, sf, Vh
                    continue
                xt = XS[:, t].reshape(R, h * p).contiguous()
                dtt = DT[:, t].contiguous()
                for k in self.ranks:
                    self._sdec[k, R].layer(0, cache[k], idx, xt, dtt, z0, m1, z0, Bt, Ct, outs[k])
                if t % 64 == 0 or t == T - 1:
                    o = torch.einsum("bhpn,bhn->bhp", S, Ch)
                    ref = Y[:, t].float()
                    yt = o + (0 if Dv is None else X[:, t].float() * Dv)
                    err = torch.maximum(
                        err,
                        (yt - ref).reshape(nl, -1).norm(dim=1)
                        / ref.reshape(nl, -1).norm(dim=1).clamp_min(1e-30),
                    )
                if t in ts:
                    o = torch.einsum("bhpn,bhn->bhp", S, Ch)
                    gt = Gd[:, t].float()
                    on = o.square().sum(-1)
                    for j, k in enumerate(self.ranks):
                        dy = outs[k].view(R, h, p) - o
                        e2 = (gt * dy).sum(-1).double().square().view(nl, b, h)
                        self.s16[l0 : l0 + nl, :, j] += e2.sum(1)
                        self.ps[l0 : l0 + nl, :, :, j] += e2
                        self.blow[j] += (dy.square().sum(-1) > 0.25 * on).sum()
            for i, l in enumerate(ls):
                self.rec_err[l] = max(self.rec_err[l].item(), float(err[i]))
            del S, X, Bm, Cm, Y, Gd, DT, XS, DTE, DA, cache, outs
        self.nmeas += b * h * NL * len(ts)

    def process(self):
        if os.environ.get("LG_FAST", "0") in (
            "1",
            "2",
        ):  # skip the diagnostic ideal scores (lg, eig) -> lg16 only
            self.engine_pass_serve() if os.environ["LG_FAST"] == "2" else self.engine_pass_fast()
            b, T = self.rec[0]["x"].shape[:2]
            self.count += len(range(self.warmup, T, self.every)) * b
            self.rec.clear()
            self.grad.clear()
            self.i = 0
            return
        self.engine_pass()
        super().process()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--calib", default="pile", choices=["wiki", "c4", "mix", "pile"])
    ap.add_argument("--ranks", default="1,2,4,8,15")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import importlib, numpy as np
    import granite_common as GC

    ranks = [int(k) for k in a.ranks.split(",")]
    assert max(ranks) <= 31, "tile-32 kernel: rank up to 31"
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    G = GC.Granite()
    model = G.model
    for prm in model.parameters():
        prm.requires_grad_(False)
    mt = model.config.model_type
    M = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
    mx = next(m for m in model.modules() if hasattr(m, "A_log"))
    col = Collector16(
        M, G.NL, mx.num_heads, mx.head_dim, mx.ssm_state_size, a.warmup, a.every, GC.dev, "topk", ranks=ranks
    )
    X = HL.calib_tokens(G.tok, a.seqs, a.seqlen, "train", a.calib)
    print(
        f"[LG16] {a.seqs} x {a.seqlen} (warmup {a.warmup}, every {a.every}) calib={a.calib} | L{G.NL} H{mx.num_heads} "
        f"P{mx.head_dim}->PE{GC.PE} N{mx.ssm_state_size} | fp16 engine rank {ranks} | batch {a.batch}",
        flush=True,
    )
    emb = model.get_input_embeddings()
    nll_sum, ntok, t0 = 0.0, 0, time.time()
    PSL = []
    for i in range(0, a.seqs, a.batch):
        x = X[i : i + a.batch].to(GC.dev)
        e = emb(x[:, :-1]).detach().requires_grad_(True)
        with torch.enable_grad():
            lg = model(inputs_embeds=e, use_cache=False).logits
            loss = F.cross_entropy(lg.flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum")
            assert torch.isfinite(loss), "loss NaN"
            loss.backward()
        del lg
        col.process()
        nll_sum += loss.item()
        ntok += x[:, 1:].numel()
        if getattr(col, "ps", None) is not None:
            PSL.append(col.ps.permute(1, 0, 2, 3).cpu().numpy())
            col.ps = None
        print(
            f"  [LG16] {min(i + a.batch, a.seqs)}/{a.seqs} nll {nll_sum / ntok:.4f} | recurrence max rel. error {col.rec_err.max():.2e} | {time.time() - t0:.0f}s",
            flush=True,
        )
    col.close()
    P = mx.head_dim
    lg16 = np.full((G.NL, mx.num_heads, P + 1), np.nan)
    if PSL:
        np.savez(
            a.out[:-4] + "_seq.npz",
            s=np.concatenate(PSL, 0),
            ranks=np.array(ranks),
            count=col.count,
            seqs=a.seqs,
        )
        print(f"[LG16] per-sequence scores saved to {a.out[:-4]}_seq.npz", flush=True)
    s16 = col.s16.cpu().numpy()
    for j, k in enumerate(ranks):
        lg16[:, :, k] = s16[:, :, j]
    out = {k: v.numpy() for k, v in col.sums.items()}
    np.savez(
        a.out,
        **out,
        lg16=lg16,
        ranks16=np.array(ranks),
        count=col.count,
        gsq=col.gsq.numpy(),
        ranks=np.arange(P + 1),
        P=P,
        N=mx.ssm_state_size,
        H=mx.num_heads,
        rec_err=col.rec_err.numpy(),
        nll=nll_sum / ntok,
    )
    blow = (col.blow / max(col.nmeas, 1)).cpu().tolist()
    print("[LG16] rank | ideal score lg | fp16 score lg16 | lg16/lg | collapse fraction (rel. error > 50%)")
    for j, k in enumerate(ranks):
        si, sf = out["lg"][:, :, k].sum() / col.count, s16[:, :, j].sum() / col.count
        print(
            f"[LG16]  {k:>2}  | {si:.4e} | {sf:.4e} | {sf / max(si, 1e-300):7.2f} | {100 * blow[j]:.3f}%",
            flush=True,
        )
    print(f"[LG16-DONE] {a.out} | count {col.count} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
