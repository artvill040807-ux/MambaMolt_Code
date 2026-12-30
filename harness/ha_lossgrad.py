#!/usr/bin/env python3
"""HRC loss scores with exact truncation: sum of (g * dy)^2, g = dLoss/dy, dy = error of rank r."""

import nemotron_dtfix  # dt lower bound in the transformers prefill
import eigh_chunk  # works around the cusolver int32 limit (eigh in batch chunks)
import argparse, math, os, time
import torch, torch.nn.functional as F


def _orth(X):
    """batched orthogonalization (Gram-Schmidt twice, matrix products only -> one shot on the GPU)"""
    cols = []
    for j in range(X.shape[-1]):
        v = X[..., j]
        if cols:
            Qp = torch.stack(cols, -1)
            for _ in range(2):
                v = v - torch.einsum("mpi,mi->mp", Qp, torch.einsum("mpi,mp->mi", Qp, v))
        cols.append(v / v.norm(dim=-1, keepdim=True).clamp_min(1e-300))
    return torch.stack(cols, -1)


def head_stats_topk(Sg, o, g, K=16, B=24, iters=6):
    """head_stats restricted to the top-B eigenspace; ranks above K take the value at K"""
    M, P, _ = Sg.shape
    dt = Sg.dtype
    gen = torch.Generator(device=Sg.device).manual_seed(0)
    Q = _orth(torch.randn(M, P, B, device=Sg.device, dtype=dt, generator=gen))
    for _ in range(iters):
        Q = _orth(Sg @ Q)
    T = Q.transpose(1, 2) @ Sg @ Q
    T = (T + T.transpose(1, 2)) / 2
    lam, W = torch.linalg.eigh(T)
    lam, W = lam.flip(-1).clamp_min(0), W.flip(-1)
    U = (Q @ W)[..., :K]
    lam = lam[:, :K]
    o, g = o.to(dt), g.to(dt)
    a = torch.einsum("mpi,mp->mi", U, o)
    gu = torch.einsum("mpi,mp->mi", U, g)
    z = torch.zeros_like(a[:, :1])
    dot = (g * o).sum(-1, keepdim=True) - torch.cat([z, (a * gu).cumsum(-1)], -1)
    oo = o.square().sum(-1, keepdim=True)
    out = (oo - torch.cat([z, a.square().cumsum(-1)], -1)).clamp_min(0)
    tot = torch.diagonal(Sg, dim1=1, dim2=2).sum(-1, keepdim=True).clamp_min(1e-300)
    en = (1 - torch.cat([z, lam.cumsum(-1)], -1) / tot).clamp_min(0)
    gsq = g.square().sum(-1)
    pad = lambda x: torch.cat([x, x[:, -1:].expand(-1, P - K)], 1)
    return dict(lg=pad(dot.square()), out=pad(out), gn=pad(gsq[:, None] * out), en=pad(en)), gsq


def head_stats(Sg, o, g, lam_dtype=torch.float64):
    lam, U = torch.linalg.eigh(Sg)
    lam, U = lam.flip(-1).clamp_min(0), U.flip(-1)
    o, g = o.to(lam_dtype), g.to(lam_dtype)
    a = torch.einsum("mpi,mp->mi", U, o)
    gu = torch.einsum("mpi,mp->mi", U, g)
    z = torch.zeros_like(a[:, :1])
    dot = (g * o).sum(-1, keepdim=True) - torch.cat([z, (a * gu).cumsum(-1)], -1)
    oo = o.square().sum(-1, keepdim=True)
    out = (oo - torch.cat([z, a.square().cumsum(-1)], -1)).clamp_min(0)
    tot = lam.sum(-1, keepdim=True).clamp_min(1e-300)
    en = 1 - torch.cat([z, lam.cumsum(-1)], -1) / tot
    gsq = g.square().sum(-1)
    return dict(lg=dot.square(), out=out, gn=gsq[:, None] * out, en=en.clamp_min(0)), gsq


class Collector:
    def __init__(self, M, NL, H, P, N, warmup, every, eig_device="cpu", stats="exact"):
        self.M, self.NL, self.H, self.P, self.N = M, NL, H, P, N
        self.warmup, self.every, self.eig_device, self.stats = warmup, every, eig_device, stats
        self.orig = M.mamba2_chunk_scan
        M.mamba2_chunk_scan = self.scan
        z = lambda: torch.zeros(NL, H, P + 1, dtype=torch.float64)
        self.sums = dict(lg=z(), out=z(), gn=z(), en=z())
        self.gsq = torch.zeros(NL, H, dtype=torch.float64)
        self.count = 0
        self.rec_err = torch.zeros(NL)
        self.rec, self.grad, self.i = {}, {}, 0

    def close(self):
        self.M.mamba2_chunk_scan = self.orig

    def scan(self, x, dt, A, B, C, *a, **kw):
        assert not a, f"{len(a)} positional scan arguments, only keyword arguments are supported"
        assert kw.get("z") is None, "models that pass z (gate) into the scan are not supported"
        out = self.orig(x, dt, A, B, C, **kw)
        y = out[0] if isinstance(out, tuple) else out
        l = self.i % self.NL
        self.i += 1
        self.rec[l] = dict(
            x=x.detach(),
            dt=dt.detach(),
            A=A.detach(),
            B=B.detach(),
            C=C.detach(),
            y=y.detach(),
            D=None if kw.get("D") is None else kw["D"].detach(),
            dt_bias=None if kw.get("dt_bias") is None else kw["dt_bias"].detach(),
            softplus=bool(kw.get("dt_softplus", False)),
            limit=kw.get("dt_limit", (0.0, float("inf"))),
        )
        assert y.requires_grad, "the scan output has no grad"
        y.register_hook(lambda gr, l=l: self.grad.__setitem__(l, gr.detach()))
        return out

    @torch.no_grad()
    def process(self):
        assert (
            len(self.rec) == self.NL and len(self.grad) == self.NL
        ), f"layer records {len(self.rec)}/{len(self.grad)} != {self.NL}"
        for l in range(self.NL):
            r, g = self.rec[l], self.grad[l]
            b, T, h, p = r["x"].shape
            G = r["B"].shape[2]
            dt = r["dt"].float() + (0 if r["dt_bias"] is None else r["dt_bias"].float())
            if r["softplus"]:
                dt = F.softplus(dt)
            lo, hi = r["limit"]
            if (lo, hi) != (0.0, float("inf")):
                dt = dt.clamp(lo, hi)
            dA = torch.exp(dt * r["A"].float())
            Bh = r["B"].float().repeat_interleave(h // G, dim=2)
            Ch = r["C"].float().repeat_interleave(h // G, dim=2)
            px = r["x"].float() * dt[..., None]
            S = torch.zeros(b, h, p, self.N, device=px.device, dtype=torch.float32)
            ts = set(range(self.warmup, T, self.every))
            Sg, O, Gr, err = [], [], [], 0.0
            Dv = (
                None if r["D"] is None else (r["D"].float()[:, None] if r["D"].dim() == 1 else r["D"].float())
            )
            for t in range(T):
                S = dA[:, t, :, None, None] * S + px[:, t, :, :, None] * Bh[:, t, :, None, :]
                if t in ts or t == T - 1:
                    o = torch.einsum("bhpn,bhn->bhp", S, Ch[:, t])
                    yt = o + (0 if Dv is None else r["x"][:, t].float() * Dv)
                    err = max(
                        err,
                        (
                            (yt - r["y"][:, t].float()).norm() / r["y"][:, t].float().norm().clamp_min(1e-30)
                        ).item(),
                    )
                    if t in ts:
                        Sd = S.double()
                        Sg.append(Sd @ Sd.transpose(-1, -2))
                        O.append(o)
                        Gr.append(g[:, t].float())
            self.rec_err[l] = max(self.rec_err[l].item(), err)
            dev = self.eig_device
            st, gsq = (head_stats_topk if self.stats == "topk" else head_stats)(
                torch.stack(Sg).reshape(-1, p, p).to(dev),
                torch.stack(O).reshape(-1, p).to(dev),
                torch.stack(Gr).reshape(-1, p).to(dev),
            )
            for k, v in st.items():
                self.sums[k][l] += v.reshape(-1, h, p + 1).sum(0).cpu()
            self.gsq[l] += gsq.reshape(-1, h).sum(0).cpu()
        self.count += (
            len(range(self.warmup, self.rec[0]["x"].shape[1], self.every)) * self.rec[0]["x"].shape[0]
        )
        self.rec.clear()
        self.grad.clear()
        self.i = 0


def calib_tokens(tok, n, T, split="train", src="wiki"):
    if src == "wiki":
        return _wiki_tokens(tok, n, T, split)
    from datasets import load_dataset

    def take(text, m):
        ids = tok(text, return_tensors="pt").input_ids[0]
        assert ids.numel() >= m * (T + 1), f"not enough tokens {ids.numel()} < {m * (T + 1)}"
        step = (ids.numel() - (T + 1)) // m
        return [ids[i * step : i * step + T + 1] for i in range(m)]

    if src == "pile":
        ds = load_dataset(
            "monology/pile-uncopyrighted", data_files={"validation": "val.jsonl.zst"}, split="validation"
        )
        return torch.stack(take("\n\n".join(ds.select(range(1000))["text"]), n))
    nw = 0 if src == "c4" else n // 2
    out = list(_wiki_tokens(tok, nw, T, split)) if nw else []
    ds = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
    out += take("\n\n".join(ds.select(range(4000))["text"]), n - nw)
    return torch.stack(out)


def _wiki_tokens(tok, n, T, split="train"):
    from datasets import load_dataset

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    need = n * (T + 1)
    assert ids.numel() >= need, f"not enough tokens {ids.numel()} < {need}"
    step = (ids.numel() - (T + 1)) // n
    return torch.stack([ids[i * step : i * step + T + 1] for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--split", default="train")
    ap.add_argument("--calib", default="wiki", choices=["wiki", "c4", "mix", "pile"])
    ap.add_argument("--eig-device", default="cpu")
    ap.add_argument("--stats", default="topk", choices=["topk", "exact"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import importlib
    import granite_common as GC

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    G = GC.Granite()
    model = G.model
    for prm in model.parameters():
        prm.requires_grad_(False)
    mt = model.config.model_type
    M = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
    mx = next(m for m in model.modules() if hasattr(m, "A_log"))
    col = Collector(
        M,
        G.NL,
        mx.num_heads,
        mx.head_dim,
        mx.ssm_state_size,
        a.warmup,
        a.every,
        a.eig_device if a.stats == "exact" else GC.dev,
        a.stats,
    )
    X = calib_tokens(G.tok, a.seqs, a.seqlen, a.split, a.calib)
    print(
        f"[LG] {a.seqs} x {a.seqlen} (warmup {a.warmup}, every {a.every}) calib={a.calib} (wiki {a.split}) | L{G.NL} H{mx.num_heads} P{mx.head_dim} N{mx.ssm_state_size}",
        flush=True,
    )
    emb = model.get_input_embeddings()
    nll_sum, ntok, t0 = 0.0, 0, time.time()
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
        print(
            f"  [LG] {min(i + a.batch, a.seqs)}/{a.seqs} nll {nll_sum / ntok:.4f} | recurrence max rel. error {col.rec_err.max():.2e} | {time.time() - t0:.0f}s",
            flush=True,
        )
    col.close()
    import numpy as np

    np.savez(
        a.out,
        **{k: v.numpy() for k, v in col.sums.items()},
        count=col.count,
        gsq=col.gsq.numpy(),
        ranks=np.arange(mx.head_dim + 1),
        P=mx.head_dim,
        N=mx.ssm_state_size,
        H=mx.num_heads,
        rec_err=col.rec_err.numpy(),
        nll=nll_sum / ntok,
    )
    print(
        f"[LG-DONE] {a.out} | count {col.count} | rec_err max {col.rec_err.max():.2e} | {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
