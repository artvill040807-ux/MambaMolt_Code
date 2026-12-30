"""Decode-only PPL: one prefill token, then 2047 decoded tokens."""

import argparse, json, math, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--methods", default="dense,rank1,rank2,rank3,rank4,rank5,rank6,rank7,rank8")
ap.add_argument("--data", default="wiki,c4")
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--out", required=True)
a = ap.parse_args()
import torch, torch.nn.functional as F
import granite_common as GC

G = GC.Granite()
os.makedirs(a.out, exist_ok=True)
rf = os.path.join(a.out, "results.json")
res = json.load(open(rf)) if os.path.exists(rf) else {}


def eq_bits(m):
    mode, k = GC.parse_method(m)
    return (
        16.0 if mode == "dense" else k * (GC.P + GC.N + 1) * 16 / (GC.P * GC.N)
    )


for d in a.data.split(","):
    ids = GC.load_tokens(G.tok, d, need=int(77 * a.seqlen * 1.4))
    n = ids.numel() // a.seqlen if d == "wiki" else min(77, ids.numel() // a.seqlen)
    X = ids[: n * a.seqlen].view(n, a.seqlen)
    print(f"\n===== {d}: {n} chunks x {a.seqlen} =====", flush=True)
    for m in a.methods.split(","):
        if m in res.get(d, {}):
            print(f"[SKIP] {d} {m}")
            continue
        G.set_method(m, a.batch)
        nll, cnt, t0 = 0.0, 0, time.time()
        for i in range(0, n, a.batch):
            x = X[i : i + a.batch].to(GC.dev)
            nr = x.shape[0]
            if nr < a.batch:
                x = torch.cat([x, x[-1:].expand(a.batch - nr, -1)], 0)
            G.begin()
            lg, pkv = G.prefill(x[:, :1])
            acc = torch.zeros((), device=GC.dev, dtype=torch.float64)
            for t in range(1, a.seqlen):
                acc += F.cross_entropy(lg[:nr], x[:nr, t], reduction="sum").double()
                if t < a.seqlen - 1:
                    lg = G.step(x[:, t : t + 1], pkv, t)
            G.end()
            nll += acc.item()
            cnt += nr * (a.seqlen - 1)
            print(
                f"    batch {i // a.batch + 1}/{math.ceil(n / a.batch)} running PPL {math.exp(nll / cnt):.4f}",
                flush=True,
            )
        p = math.exp(nll / cnt)
        res.setdefault(d, {})[m] = {
            "ppl": p,
            "chunks": n,
            "eq_bits": eq_bits(m),
            "reortho": os.environ.get("REORTHO", "0"),
        }
        json.dump(res, open(rf, "w"), indent=1)
        print(
            f"[RESULT] {d:5s} {m:7s} bits {eq_bits(m):5.2f} PPL {p:.4f} ({time.time() - t0:.0f}s)", flush=True
        )
ds = a.data.split(",")
print("\n===== summary =====\n" + f"{'method':8s} {'bits':>6s} " + " ".join(f"{d:>9s}" for d in ds))
for m in a.methods.split(","):
    print(
        f"{m:8s} {eq_bits(m):6.2f} "
        + " ".join(f"{res.get(d, {}).get(m, {}).get('ppl', float('nan')):9.4f}" for d in ds)
    )
print("[DONE]")
