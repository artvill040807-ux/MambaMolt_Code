"""gdn_ppl.py with per-head ranks."""

import os, json, math, time, argparse, torch
import fla_molt as FM, fla_molt_hr as HRM
from transformers import AutoTokenizer, AutoModelForCausalLM
from gdn_data import texts, C4_CHUNKS

ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--alloc", required=True, help="json#key,json#key")
ap.add_argument("--names", required=True)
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
for name, pk in zip(a.names.split(","), a.alloc.split(",")):
    if name in res:
        print("[SKIP]", name, res[name], flush=True)
        continue
    R = HRM.load_alloc(pk)
    HRM.set_alloc(m, R)
    FM.CFG.update(decode_only=True)
    print(
        f"[HR] {name} = {pk} | mean rank {sum(map(sum, R)) / sum(map(len, R)):.3f} | kmax {FM.CFG['rank']}",
        flush=True,
    )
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
            f"[{name}] {min(i + a.batch, nc)}/{nc} running ppl {math.exp(nll / cnt):.4f} | {time.time() - t0:.0f}s",
            flush=True,
        )
    res[name] = round(math.exp(nll / cnt), 4)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[RESULT] {name} seqlen {a.seqlen} chunks {nc} ppl {res[name]}", flush=True)
HRM.set_alloc(m, None)
