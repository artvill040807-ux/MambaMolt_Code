"""RULER retrieval tasks: dense prefill, compressed decode, greedy, at most 128 tokens.

Generation stops once every reference is found; the score only checks containment.
"""

import argparse, json, os, re, time

ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True)
ap.add_argument("--data", required=True, help="RULER prepare.py --save_dir (per model)")
ap.add_argument("--tasks", default="niah_single_3,niah_multikey_2,niah_multivalue,niah_multiquery")
ap.add_argument("--limit", type=int, default=100, help="items per task")
ap.add_argument("--max_new_tokens", type=int, default=128)
ap.add_argument(
    "--chat",
    action="store_true",
    help="post-trained models: chat template + system /no_think + answer prefix",
)
ap.add_argument(
    "--system",
    default="/no_think",
    help="system content with --chat (turns thinking off). none = no system message",
)
ap.add_argument(
    "--shard", default="0/1", help="k/n: only items with index i %% n == k (to split across processes)"
)
ap.add_argument(
    "--no_early_stop", action="store_true", help="for checking: always generate up to 128 tokens (or EOS)"
)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import torch
import granite_common as GC

G = GC.Granite()
tok = G.tok
G.set_method(a.method, 1)
TASKS = a.tasks.split(",")
cond = {
    "model": G.name,
    "method": a.method,
    "tasks": TASKS,
    "max_new_tokens": a.max_new_tokens,
    "decoding": "greedy",
    "template": f"chat(system={a.system}) + answer_prefix" if a.chat else "RULER base + answer_prefix",
    "metric": "string_match_all",
    "dense_fp16": GC.DENSE_FP16,
    "data": os.path.abspath(a.data),
}
res = json.load(open(a.out)) if os.path.exists(a.out) else {"config": cond, "results": {}}
if res["config"] != cond:
    raise SystemExit(f"[STOP] existing results were produced under different conditions: {a.out}")
print("[COND]", json.dumps(cond), flush=True)


def post(s):  # RULER evaluate.py postprocess_pred
    return re.sub(r"[\x00-\x1f]", "\n", s.strip()).strip()


def score(pred, refs):  # RULER string_match_all (one item)
    p = pred.lower()
    return sum(1.0 for r in refs if r.lower() in p) / len(refs)


t_all = time.time()
PROMPT_SHOWN = []
SH_K, SH_N = (int(x) for x in a.shard.split("/"))
for task in TASKS:
    rows = [json.loads(l) for l in open(os.path.join(a.data, task, "validation.jsonl"))][: a.limit]
    R = res["results"].setdefault(task, {})
    for i, ex in enumerate(rows):
        key = str(i)
        if key in R or i % SH_N != SH_K:
            continue
        t0 = time.time()
        refs = [str(x) for x in ex["outputs"]]
        if a.chat:
            msgs = ([] if a.system == "none" else [{"role": "system", "content": a.system}]) + [
                {"role": "user", "content": ex["input"]}
            ]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + ex.get(
                "answer_prefix", ""
            )
            if not PROMPT_SHOWN:
                PROMPT_SHOWN.append(1)
                print(f"[PROMPT] tail {txt[-220:]!r}", flush=True)
            ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        else:
            ids = tok(ex["input"] + ex.get("answer_prefix", ""), return_tensors="pt").input_ids.cuda()
        G.begin()
        lg, pkv = G.prefill(ids)
        pos = ids.shape[1]
        tp = time.time() - t0
        gen, stop = [], "max_tokens"
        for step in range(a.max_new_tokens):
            tid = int(lg[0].argmax())
            if tid == tok.eos_token_id:
                stop = "eos"
                break
            gen.append(tid)
            if not a.no_early_stop and score(tok.decode(gen, skip_special_tokens=True), refs) == 1.0:
                stop = "all_found"
                break
            if step == a.max_new_tokens - 1:
                break
            lg = G.step(torch.tensor([[tid]], device=GC.dev), pkv, pos)
            pos += 1
        G.end()
        del pkv
        pred = post(tok.decode(gen, skip_special_tokens=True))
        s = score(pred, refs)
        R[key] = {
            "score": s,
            "refs": refs,
            "pred": pred,
            "tokens": len(gen),
            "stop": stop,
            "prompt_tokens": int(ids.shape[1]),
        }
        done = len(R)
        if done % 10 == 0 or i == len(rows) - 1:
            json.dump(res, open(a.out, "w"), indent=1)
        acc = 100 * sum(v["score"] for v in R.values()) / done
        print(
            f"[{task} {done}/{len(rows)}] {acc:.2f}% | this item {100 * s:.0f}% tok={len(gen)} stop={stop} len={ids.shape[1]} | prefill {tp:.1f}s total {time.time() - t0:.1f}s",
            flush=True,
        )
    json.dump(res, open(a.out, "w"), indent=1)
    torch.cuda.empty_cache()
per = {
    t: 100 * sum(v["score"] for v in res["results"][t].values()) / len(res["results"][t])
    for t in TASKS
    if res["results"].get(t)
}
avg = sum(per.values()) / len(per)
print(
    f"[DONE] granite ruler method={a.method} "
    + " ".join(f"{t}:{v:.2f}" for t, v in per.items())
    + f" | avg {avg:.2f} | n/task {a.limit} | {time.time() - t_all:.0f}s",
    flush=True,
)
