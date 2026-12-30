"""PPL over 8192 decoded tokens (32 texts), per-token NLL saved."""

import argparse, hashlib, math, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--method")
ap.add_argument("--data", choices=["wiki", "c4", "pile"], required=True)
ap.add_argument("--seq", type=int, default=8193)
ap.add_argument("--prefill", type=int, default=1)
ap.add_argument("--max_streams", type=int, default=32)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--out")
ap.add_argument("--summary", action="store_true")
ap.add_argument("--dir")
a = ap.parse_args()
import numpy as np, torch, torch.nn.functional as F


def summarize():
    def load(t):
        f = f"{a.dir}/{a.data}_{t}.pt"
        if not os.path.exists(f):
            return None
        nl = torch.load(f)["nll"]
        return np.stack([nl[k].double().numpy() for k in sorted(nl, key=int)])

    dl = lambda x, d: 100 * (math.exp(x.mean() - d.mean()) - 1)

    def ci(x, d):
        i = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
        return np.percentile(100 * (np.exp(x.mean(1)[i].mean(1) - d.mean(1)[i].mean(1)) - 1), [2.5, 97.5])

    dn = load("dense")
    if dn is None:
        print("no Dense run")
        return
    K = dn.shape[1] // 1024
    print(
        f"\n## granite {a.data} (stream {dn.shape[0]}) | Dense cumulative PPL: "
        + " ".join(f"{math.exp(dn[:, :k*1024].mean()):.3f}" for k in range(1, K + 1))
    )
    for t, nm in [("rank4", "R4"), ("rank8", "R8")]:
        x = load(t)
        if x is None or x.shape != dn.shape:
            print(f"  {nm:7} --")
            continue
        cum = [
            (dl(x[:, : k * 1024], dn[:, : k * 1024]), *ci(x[:, : k * 1024], dn[:, : k * 1024]))
            for k in range(1, K + 1)
        ]
        win = [dl(x[:, (k - 1) * 1024 : k * 1024], dn[:, (k - 1) * 1024 : k * 1024]) for k in range(1, K + 1)]
        print(
            f"  {nm:7} cum. PPL: "
            + " ".join(f"{math.exp(x[:, :k*1024].mean()):.3f}" for k in range(1, K + 1))
        )
        print(f"  {'':7} cum. Δ%: " + "  ".join(f"{c:+.2f}[{l:+.2f},{h:+.2f}]" for c, l, h in cum))
        print(f"  {'':7} window Δ%: " + "  ".join(f"{w:+.2f}" for w in win))


if a.summary:
    summarize()
    raise SystemExit

import granite_common as GC

G = GC.Granite()
if a.data == "pile":  # the same Pile source as calibration, one sequence-length document per stream
    import ha_lossgrad as HL

    ids = HL.calib_tokens(G.tok, a.max_streams, a.seq, "train", "pile").reshape(-1)
else:
    ids = GC.load_tokens(G.tok, a.data, need=a.max_streams * a.seq)
S = min(a.max_streams, ids.numel() // a.seq)
X = ids[: S * a.seq].view(S, a.seq)
sha = hashlib.sha1(X.numpy().tobytes()).hexdigest()[:12]
P, D = a.prefill, a.seq - a.prefill
print(
    f"[DATA] {a.data} tokens={ids.numel()} streams={S} x {a.seq} (prefill {P} + decode {D}) sha1={sha}",
    flush=True,
)
G.set_method(a.method, a.batch)
res, t_all = {}, time.time()
for i in range(0, S, a.batch):
    x = X[i : i + a.batch].to(GC.dev)
    nr = x.shape[0]
    if nr < a.batch:
        x = torch.cat([x, x[-1:].expand(a.batch - nr, -1)], 0)
    G.begin()
    t0 = time.time()
    lg, pkv = G.prefill(x[:, :P])
    nll = torch.empty(a.batch, D, device=GC.dev)
    for j in range(D):
        t = P + j
        nll[:, j] = F.cross_entropy(lg, x[:, t], reduction="none")
        if t == a.seq - 1:
            break
        lg = G.step(x[:, t : t + 1], pkv, t)
        if (j + 1) % 1024 == 0:
            print(
                f"    {j + 1}/{D}  cum PPL {torch.exp(nll[:nr, :j + 1].mean()).item():.4f}  "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    G.end()
    for r in range(nr):
        res[str(i + r)] = nll[r].cpu()
cond = {
    "model": G.name,
    "method": a.method,
    "data": a.data,
    "seq": a.seq,
    "prefill": P,
    "sha1": sha,
    "sweeps": GC.SWEEPS,
    "dense_fp16": GC.DENSE_FP16,
}
torch.save({"config": cond, "nll": res}, a.out)
allt = torch.stack([res[k] for k in sorted(res, key=int)])
print(
    f"[DONE] granite {a.data} method={a.method} S={S} PPL@1K..{D // 1024}K: "
    + " ".join(f"{torch.exp(allt[:, :j].mean()).item():.4f}" for j in range(1024, D + 1, 1024))
    + f" | {time.time() - t_all:.0f}s",
    flush=True,
)
