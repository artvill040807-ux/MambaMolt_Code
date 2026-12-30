#!/usr/bin/env python3
"""Decode-only PPL with per-head ranks."""

import argparse, json, math, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--alloc", default=None)
ap.add_argument("--names", required=True)
ap.add_argument("--data", default="wiki")
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--batch", type=int, default=147)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
import torch, torch.nn.functional as F
import granite_common as GC

G = GC.Granite()
os.makedirs(a.out, exist_ok=True)
A = {}
for _f in (a.alloc.split(",") if a.alloc else []):
    A.update(json.load(open(os.path.expanduser(_f))))
rf = os.path.join(a.out, "results.json")
res = json.load(open(rf)) if os.path.exists(rf) else {}
DENSE = 99
HR_FP32 = {int(x) for x in os.environ.get("HR_FP32", "").split(",") if x}
HR_SW = {
    int(k): int(v) for k, v in (kv.split(":") for kv in os.environ.get("HR_SWEEPS", "").split(",") if kv)
}
HR_FUSED = os.environ.get("HR_FUSED", "0") == "1"  # 1: hr_fused engine


class HR:
    def __init__(self, al, B, H, L):
        ks = sorted({x for v in al.values() for x in v})
        assert DENSE not in ks, "dense allocation is not supported here"
        self.ks, self.kmax, self.idx, self.nreal, self.eng = ks, max(ks), {}, {}, {}
        self.fused = None
        if HR_FUSED:
            assert not HR_FP32 and not HR_SW, "HR_FUSED does not support HR_FP32/HR_SWEEPS"
            import hr_fused as HF

            self.fused = HF.HRFused(
                al, B, L, GC.PE, GC.N, GC.SWEEPS, GC.FDT, GC.SDT, GC.GL, GC.USE_GRAPH, GC.OVERLAP
            )
            cnt = {}
            for (g_, r_), b_ in self.fused.blk.items():
                cnt[r_] = cnt.get(r_, 0) + b_["M"]
            self.sizes = cnt
            self.cfg = {r: ("fused-" + str(GC.FDT).replace("torch.", ""), GC.SWEEPS) for r in ks}
            return
        for r in ks:
            rows = []
            for l in range(L):
                kh = torch.tensor(al[str(l)], device=GC.dev).repeat(B)
                rows.append((kh == r).nonzero().squeeze(1))
            M = max(1, max(x.numel() for x in rows))
            self.nreal[r] = [x.numel() for x in rows]
            self.idx[r] = [
                torch.cat(
                    [
                        x,
                        (x[:1] if x.numel() else torch.zeros(1, dtype=torch.long, device=GC.dev)).expand(
                            M - x.numel()
                        ),
                    ]
                )
                for x in rows
            ]
            old = (GC.FDT, GC.SDT, GC.SWEEPS)
            if r in HR_FP32:
                GC.FDT = GC.SDT = torch.float32
            if r in HR_SW:
                GC.SWEEPS = HR_SW[r]
            self.eng[r] = GC.RankEngine(r, M, L)
            self.cfg = getattr(self, "cfg", {})
            self.cfg[r] = (str(GC.FDT).replace("torch.", ""), GC.SWEEPS)
            GC.FDT, GC.SDT, GC.SWEEPS = old
        self.sizes = {r: self.idx[r][0].numel() for r in ks}

    def sync(self):
        if self.fused is not None:
            self.fused.sync()
        for e in self.eng.values():
            e.sync()


def hr_ref(state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, **kw):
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
    if key not in G.layer_of:
        G.layer_of[key] = len(G.layer_of)
    l = G.layer_of[key]
    BH = b * h
    pp, qq = F.pad(pv.reshape(BH, GC.P), (0, GC.PE - GC.P)).contiguous(), Bh.reshape(BH, GC.N).contiguous()
    cc, dd = Ch.reshape(BH, GC.N).contiguous(), d.reshape(BH).contiguous()
    if l not in G.fact:
        old = (GC.FDT, GC.SDT)
        GC.FDT = GC.SDT = torch.float32
        U, S, V = GC.handoff(state, HRS.kmax)
        GC.FDT, GC.SDT = old
        if HRS.fused is not None:
            HRS.fused.set_state(l, U, S, V)
        for r, e in HRS.eng.items():
            i = HRS.idx[r][l]
            e.set_state(l, U[i, :r].contiguous(), S[i, :r].contiguous(), V[i, :r].contiguous())
        G.fact[l] = True
    if HRS.fused is not None:
        y = HRS.fused.step_layer(l, pp, qq, cc, dd)
    else:
        y = torch.empty(BH, GC.PE, device=pp.device, dtype=torch.float32)
    for r, e in HRS.eng.items():
        i = HRS.idx[r][l]
        n = HRS.nreal[r][l]
        yr = e.step_layer(l, pp[i], qq[i], cc[i], dd[i])
        if n:
            y[i[:n]] = yr[:n].float()
    y = y[:, : GC.P].reshape(b, h, GC.P)
    if D is not None:
        Df = D.float()
        Df = Df[:, None] if Df.dim() == 1 else Df
        y = y + x.float() * Df
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(x.dtype)


HRS = None
for d in a.data.split(","):
    ids = GC.load_tokens(G.tok, d, need=int(77 * a.seqlen * 1.4))
    n = ids.numel() // a.seqlen if d == "wiki" else min(77, ids.numel() // a.seqlen)
    if a.limit:
        n = min(n, a.limit)
    X = ids[: n * a.seqlen].view(n, a.seqlen)
    tag = d if not a.limit else f"{d}_{n}"
    print(f"\n===== {d}: {n} chunks x {a.seqlen} (batch {a.batch}) =====", flush=True)
    for name in a.names.split(","):
        if name in res.get(tag, {}):
            print(f"[SKIP] {tag} {name}")
            continue
        if HRS is not None:
            HRS.sync()
            HRS = None
            torch.cuda.empty_cache()
        G.__dict__.pop("_ref", None)
        if name == "dense" or name.startswith(("rank", "gs1", "gs2")):
            G.set_method(name, a.batch)
            avg = float(GC.parse_method(name)[1])
            how = "standard path"
        else:
            al = A[name]
            assert len(al) == G.NL, f"allocation has {len(al)} layers != {G.NL}"
            if sorted(map(int, al)) != list(range(G.NL)):
                ks_ = sorted(al, key=int)
                al = {str(i): al[k] for i, k in enumerate(ks_)}
                print(
                    f"  [KEYMAP] allocation keys {ks_[:3]}..{ks_[-1]} -> harness layers 0..{G.NL - 1}",
                    flush=True,
                )
            if G.eng is not None:
                G.eng.sync()
                G.eng = None
                torch.cuda.empty_cache()
            G.mode, G.k = "hr", 0
            HRS = HR(al, a.batch, len(next(iter(al.values()))), G.NL)
            G._ref = hr_ref
            flat = [x for v in al.values() for x in v]
            avg = sum(flat) / len(flat)
            how = "kernel groups " + ", ".join(
                f"r{r}×{HRS.sizes[r]} rows({HRS.cfg[r][0]},sw{HRS.cfg[r][1]})" for r in HRS.ks
            )
        print(f"[KERNEL] {name}: mean rank {avg:.2f} ({how})", flush=True)
        nll, cnt, t0, nb = 0.0, 0, time.time(), math.ceil(n / a.batch)
        for bi, i in enumerate(range(0, n, a.batch)):
            x = X[i : i + a.batch].to(GC.dev)
            nr = x.shape[0]
            if nr < a.batch:
                x = torch.cat([x, x[-1:].expand(a.batch - nr, -1)], 0)
            if HRS is not None:
                HRS.sync()
            G.begin()
            lg, pkv = G.prefill(x[:, :1])
            acc = torch.zeros((), device=GC.dev, dtype=torch.float64)
            for t in range(1, a.seqlen):
                acc += F.cross_entropy(lg[:nr], x[:nr, t], reduction="sum").double()
                if t < a.seqlen - 1:
                    lg = G.step(x[:, t : t + 1], pkv, t)
            if HRS is not None:
                HRS.sync()
            G.end()
            nll += acc.item()
            cnt += nr * (a.seqlen - 1)
        p = math.exp(nll / cnt)
        res.setdefault(tag, {})[name] = {"ppl": p, "chunks": n, "avg_rank": avg, "how": how}
        json.dump(res, open(rf, "w"), indent=1)
        print(
            f"[RESULT] {tag:8s} {name:10s} avg {avg:5.2f} PPL {p:.4f} ({time.time() - t0:.0f}s)", flush=True
        )
print("[DONE]")
