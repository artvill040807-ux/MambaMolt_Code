#!/usr/bin/env python3
"""HRC loss scores for the pure GDN model (same score as serving/qwen_lossgrad16.py)."""

import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from einops import rearrange

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fla_molt as FM
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

GL = FM.GL
dev = "cuda"
REC, ON = {}, [False]


def _rec_forward(
    self,
    hidden_states,
    attention_mask=None,
    past_key_values=None,
    use_cache=False,
    output_attentions=False,
    **kw,
):
    if not ON[0]:
        return FM._molt_forward(
            self,
            hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kw,
        )
    h = hidden_states
    q, _ = self.q_conv1d(x=self.q_proj(h), cache=None, output_final_state=False)
    k, _ = self.k_conv1d(x=self.k_proj(h), cache=None, output_final_state=False)
    v, _ = self.v_conv1d(x=self.v_proj(h), cache=None, output_final_state=False)
    q, k = (rearrange(x, "b t (h d) -> b t h d", d=self.head_k_dim).float() for x in (q, k))
    v = rearrange(v, "b t (h d) -> b t h d", d=self.head_v_dim).float()
    q = FM._l2n(q) * self.head_k_dim**-0.5
    k = FM._l2n(k)  # same input transform as fla_molt
    g, beta = FM._gates(self, h)
    dt = h.dtype
    o, _ = chunk_gated_delta_rule(
        q=q.to(dt),
        k=k.to(dt),
        v=v.to(dt),
        g=g,
        beta=beta.to(dt),
        scale=1.0,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
    )  # exact output (differentiable)
    r = REC[self._lidx] = dict(
        q=q.detach(),
        k=k.detach(),
        v=v.detach(),
        g=g.detach().float(),
        beta=beta.detach().float(),
        o=o.detach().float(),
    )
    o.register_hook(lambda gr, r=r: r.__setitem__("grad", gr.detach().float()))
    return FM._finish(self, o, h), None, past_key_values


GL.GatedDeltaNet.forward = _rec_forward


@torch.no_grad()
def engine(NL, ranks, warmup, every, s16, PS, rec_err):
    b, T, H, K = REC[0]["k"].shape
    V = REC[0]["v"].shape[-1]
    n = NL * b * H
    cat = lambda key: torch.cat([REC[l][key] for l in range(NL)], 0)  # [NL*b, T, H, ...] layer-major
    nt = lambda x: x.permute(0, 2, 1, *range(3, x.dim())).reshape(n, T, *x.shape[3:])
    qs, ks, vs, als, bes = nt(cat("q")), nt(cat("k")), nt(cat("v")), nt(cat("g").exp()), nt(cat("beta"))
    gr, oref = nt(cat("grad")), nt(cat("o"))
    S = torch.zeros(n, V, K, device=dev)
    st = {}
    err = torch.zeros(NL, device=dev)
    ts = set(range(warmup, T, every))
    nm = 0
    for t in range(T):
        a1, b1, kf, qf, vf = als[:, t], bes[:, t], ks[:, t], qs[:, t], vs[:, t]
        u = b1[:, None] * (vf - a1[:, None] * torch.einsum("nvk,nk->nv", S, kf))  # exact recurrence (fp32)
        S = a1[:, None, None] * S + u[:, :, None] * kf[:, None, :]
        o = torch.einsum("nvk,nk->nv", S, qf)
        if t % 64 == 0:
            e = (o - oref[:, t]).reshape(NL, -1).norm(dim=1) / oref[:, t].reshape(NL, -1).norm(
                dim=1
            ).clamp_min(1e-30)
            err = torch.maximum(err, e)
        if t == 0:  # handoff (same as fla_molt)
            for kk in ranks:
                st[kk] = FM._handoff(S, kk)
            continue
        meas = t in ts
        for j, kk in enumerate(ranks):
            U, s, W = st[kk]
            y, U, s, W = FM._step(U.float(), s.float(), W.float(), qf, kf, vf, a1, b1)
            st[kk] = (U.to(FM.FDT), s.to(FM.FDT), W.to(FM.FDT))
            if meas:
                e2 = (gr[:, t] * (y - o)).sum(-1).double().view(NL, b, H).square()
                s16[:, :, j] += e2.sum(1)
                PS[..., j] += e2
        if meas:
            nm += b
    for l in range(NL):
        rec_err[l] = max(rec_err[l], float(err[l]))
    return nm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", type=int, default=400)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--calib", default="pile")
    ap.add_argument("--ranks", default="1,2,4,8,11,15")
    a = ap.parse_args()
    ranks = [int(x) for x in a.ranks.split(",")]
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from ha_lossgrad import calib_tokens

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gdn = sorted([m for m in model.modules() if isinstance(m, GL.GatedDeltaNet)], key=lambda m: m.layer_idx)
    for i, m in enumerate(gdn):
        m._lidx = i
    model.get_input_embeddings().register_forward_hook(lambda m, i, out: out.requires_grad_(True))
    NL, H, V, K = len(gdn), gdn[0].num_heads, gdn[0].head_v_dim, gdn[0].head_k_dim
    assert gdn[0].num_v_heads == H, "num_v_heads != num_heads"
    X = calib_tokens(tok, a.seqs, a.seqlen, "train", a.calib)
    print(
        f"[GLG16] {a.seqs} x {a.seqlen} (warmup {a.warmup}, every {a.every}) calib={a.calib} | GDN L{NL} H{H} V{V} K{K} | "
        f"ranks {ranks} | batch {a.batch} | engine fla_molt",
        flush=True,
    )
    s16 = torch.zeros(NL, H, len(ranks), dtype=torch.float64, device=dev)
    gsq = torch.zeros(NL, H, dtype=torch.float64)
    rec_err = [0.0] * NL
    nll_sum, ntok, count, t0, PSL = 0.0, 0, 0, time.time(), []
    for i in range(0, a.seqs, a.batch):
        x = X[i : i + a.batch].to(dev)
        REC.clear()
        if i == 0:  # check: recorded forward = original FLA forward
            ON[0] = False
            FM.CFG.update(rank=0)
            with torch.no_grad():
                lg0 = model(input_ids=x[:, :-1], use_cache=False).logits.float()
                nll0 = F.cross_entropy(lg0.flatten(0, 1), x[:, 1:].flatten()).item()
                del lg0
        ON[0] = True
        with torch.enable_grad():
            lg = model(input_ids=x[:, :-1], use_cache=False).logits
            loss = F.cross_entropy(lg.flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum")
            assert torch.isfinite(loss), "loss NaN"
            loss.backward()
        ON[0] = False
        del lg
        assert len(REC) == NL and all(
            "grad" in r for r in REC.values()
        ), f"captured {len(REC)}/{NL} GDN layers"
        if i == 0:
            print(
                f"[GLG16] check: recorded forward nll {loss.item() / x[:, 1:].numel():.4f} vs original FLA forward {nll0:.4f} (should be nearly equal)",
                flush=True,
            )
        for l in range(NL):
            gsq[l] += REC[l]["grad"].square().sum((0, 1, 3)).double().cpu()
        PS = torch.zeros(NL, x.shape[0], H, len(ranks), dtype=torch.float64, device=dev)
        count += engine(NL, ranks, a.warmup, a.every, s16, PS, rec_err)
        PSL.append(PS.permute(1, 0, 2, 3).cpu().numpy())
        nll_sum += loss.item()
        ntok += x[:, 1:].numel()
        REC.clear()
        torch.cuda.empty_cache()
        print(
            f"  [GLG16] {min(i + a.batch, a.seqs)}/{a.seqs} nll {nll_sum / ntok:.4f} | recurrence max rel. error {max(rec_err):.2e} | "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    lg16 = np.full((NL, H, V + 1), np.nan)
    for j, kk in enumerate(ranks):
        lg16[:, :, kk] = s16[:, :, j].cpu().numpy()
    np.savez(
        a.out,
        lg=np.full_like(lg16, np.nan),
        lg16=lg16,
        ranks16=np.array(ranks),
        count=count,
        gsq=gsq.numpy(),
        ranks=np.arange(V + 1),
        P=V,
        N=K,
        H=H,
        rec_err=np.array(rec_err, dtype=np.float32),
        nll=nll_sum / ntok,
    )
    np.savez(
        a.out[:-4] + "_seq.npz", s=np.concatenate(PSL, 0), ranks=np.array(ranks), count=count, seqs=a.seqs
    )
    for j, kk in enumerate(ranks):
        print(
            f"[GLG16] rank {kk:>2} | score sum / count {s16[:, :, j].sum().item() / max(count, 1):.4e}",
            flush=True,
        )
    print(f"[GLG16-DONE] {a.out} (+ _seq.npz) | count {count} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
