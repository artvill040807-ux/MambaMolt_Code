"""gdn_ruler.py with per-head ranks."""

import sys, os, json, re, time, torch
import fla_molt as FM, fla_molt_hr as HRM
from transformers import AutoTokenizer, AutoModelForCausalLM

repo, data, limit, outdir, tasks, methods = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    sys.argv[4],
    sys.argv[5].split(","),
    sys.argv[6].split(","),
)
tok = AutoTokenizer.from_pretrained(repo)
m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).cuda().eval()
post = lambda s: re.sub(r"[\x00-\x1f]", "\n", s).strip()
score = lambda p, refs: sum(r.lower() in p.lower() for r in refs) / len(refs)


@torch.no_grad()
def answer(prompt, refs, rank, maxnew=128):
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    FM.CFG.update(rank=rank, decode_only=False)
    FM.reset(m)
    o = m(input_ids=ids, use_cache=(rank == 0))
    pkv = o.past_key_values if rank == 0 else None
    gen = []
    for i in range(maxnew):
        nxt = o.logits[:, -1].argmax(-1)
        if nxt.item() == tok.eos_token_id:
            break
        gen.append(nxt.item())
        if i % 4 == 3 and score(post(tok.decode(gen, skip_special_tokens=True)), refs) == 1.0:
            break
        o = m(input_ids=nxt[:, None], past_key_values=pkv, use_cache=(rank == 0))
        if rank == 0:
            pkv = o.past_key_values
    return post(tok.decode(gen, skip_special_tokens=True))


for meth in methods:
    out = f"{outdir}/{meth}.json"
    if os.path.exists(out):
        print("[SKIP]", meth, open(out).read(), flush=True)
        continue
    name, _, spec = meth.partition("=")
    HRM.set_alloc(m, HRM.load_alloc(spec))
    rank = FM.CFG["rank"]
    meth = name
    out = f"{outdir}/{meth}.json"
    res = {}
    t0 = time.time()
    print(f"[HR] {name} = {spec} kmax {rank}", flush=True)
    for t in tasks:
        rows = [json.loads(l) for l in open(f"{data}/{t}/validation.jsonl")][:limit]
        sc = [
            score(answer(ex["input"] + ex.get("answer_prefix", ""), ex["outputs"], rank), ex["outputs"])
            for ex in rows
        ]
        res[t] = round(100 * sum(sc) / len(sc), 2)
        print(f"[{meth}] {t} {res[t]} (n={len(sc)}) | {time.time() - t0:.0f}s", flush=True)
    res["avg"] = round(sum(res[t] for t in tasks) / len(tasks), 2)
    json.dump(res, open(out, "w"))
    print(f"[DONE] {meth} {res} | {time.time() - t0:.0f}s", flush=True)
