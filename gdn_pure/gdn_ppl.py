"""Decode-only PPL on WikiText-2 for the pure GDN model."""

import os, json, math, time, argparse, torch
import fla_molt as FM
from transformers import AutoTokenizer, AutoModelForCausalLM
from gdn_data import texts, C4_CHUNKS

ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--methods", default="dense,r8,r4")
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--max_chunks", type=int, default=0)
ap.add_argument("--out")
ap.add_argument("--data", default="wiki", choices=["wiki", "c4"])
a = ap.parse_args()
if a.data == "c4":
    a.max_chunks = C4_CHUNKS
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
ids = tok(
    "\n\n".join(texts(a.data, a.seqlen)),
    return_tensors="pt",
    add_special_tokens=False,
).input_ids[0]
nc = ids.numel() // a.seqlen
nc = min(nc, a.max_chunks) if a.max_chunks else nc
X = ids[: nc * a.seqlen].view(nc, a.seqlen)
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for meth in a.methods.split(","):
    if meth in res:
        print("[SKIP]", meth, res[meth], flush=True)
        continue
    FM.CFG.update(rank=0 if meth == "dense" else int(meth[1:]), decode_only=True)
    t0 = time.time()
    nll, cnt = 0.0, 0
    for i in range(0, nc, a.batch):
        x = X[i : i + a.batch].cuda()
        FM.reset(m)
        with torch.no_grad():
            lg = m(input_ids=x, use_cache=False).logits.float()
        nll += torch.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum"
        ).item()
        cnt += x[:, 1:].numel()
        del lg
        print(
            f"[{meth}] {min(i + a.batch, nc)}/{nc} running ppl {math.exp(nll / cnt):.4f} | {time.time() - t0:.0f}s",
            flush=True,
        )
    res[meth] = round(math.exp(nll / cnt), 4)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[RESULT] {meth} seqlen {a.seqlen} chunks {nc} ppl {res[meth]}", flush=True)
