#!/usr/bin/env python3
"""PPL of the Dense baseline with an FP32, FP16 or BF16 state."""

import argparse, json, math, os, time
import torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="native,fp16,bf16,fp32")
ap.add_argument("--data", default="wiki,c4")
ap.add_argument("--limit", type=int, default=16)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--out", required=True)
a = ap.parse_args()
import granite_common as GC

GC.DENSE_FP16 = False
MODE = [None]
SH = {}
SEEN = []
_orig = GC.Granite._ssu


def _ssu(self, *aa, **kw):
    if self.mode != "dense":
        return _orig(self, *aa, **kw)
    st = aa[0] if aa else kw["state"]
    if not SEEN:
        SEEN.append(1)
        print(f"[DTYPE] SSM state dtype of the model cache = {st.dtype}", flush=True)
    m = MODE[0]
    if m in ("fp16", "bf16"):
        dt = torch.float16 if m == "fp16" else torch.bfloat16
        st.copy_(st.to(dt))
        out = _orig(self, *aa, **kw)
        st.copy_(st.to(dt))
        return out
    if m == "fp32":
        key = st.data_ptr()
        if key not in SH:
            SH[key] = st.float().clone()
        kk = {k: v for k, v in kw.items() if k in self._ssu_params}
        if aa:
            return self._ssu_k(SH[key], *aa[1:], **kk)
        kk["state"] = SH[key]
        return self._ssu_k(**kk)
    return _orig(self, *aa, **kw)


GC.Granite._ssu = _ssu
G = GC.Granite()
os.makedirs(a.out, exist_ok=True)
rf = os.path.join(a.out, "results.json")
res = json.load(open(rf)) if os.path.exists(rf) else {}
for d in a.data.split(","):
    ids = GC.load_tokens(G.tok, d, need=int(77 * a.seqlen * 1.4))
    n = ids.numel() // a.seqlen if d == "wiki" else min(77, ids.numel() // a.seqlen)
    n = min(n, a.limit) if a.limit else n
    X = ids[: n * a.seqlen].view(n, a.seqlen)
    tag = f"{d}_{n}"
    for m in a.modes.split(","):
        if m in res.get(tag, {}):
            print(f"[SKIP] {tag} {m}")
            continue
        MODE[0] = m
        G.set_method("dense", a.batch)
        nll, cnt, t0 = 0.0, 0, time.time()
        for i in range(0, n, a.batch):
            x = X[i : i + a.batch].to(GC.dev)
            nr = x.shape[0]
            if nr < a.batch:
                x = torch.cat([x, x[-1:].expand(a.batch - nr, -1)], 0)
            SH.clear()
            G.begin()
            lg, pkv = G.prefill(x[:, :1])
            acc = torch.zeros((), device=GC.dev, dtype=torch.float64)
            with torch.no_grad():
                for t in range(1, a.seqlen):
                    acc += F.cross_entropy(lg[:nr].float(), x[:nr, t], reduction="sum").double()
                    if t < a.seqlen - 1:
                        lg = G.step(x[:, t : t + 1], pkv, t)
            G.end()
            nll += acc.item()
            cnt += nr * (a.seqlen - 1)
        p = math.exp(nll / cnt)
        res.setdefault(tag, {})[m] = p
        json.dump(res, open(rf, "w"), indent=1)
        print(f"[RESULT] {tag:8s} Dense-{m:6s} PPL {p:.4f} ({time.time() - t0:.0f}s)", flush=True)
print("[DONE]")
