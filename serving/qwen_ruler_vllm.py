"""RULER for Qwen3.5 in vLLM."""

import argparse, json, os, re, time

os.environ.setdefault(
    "VLLM_ENABLE_V1_MULTIPROCESSING", "0"
)  # same as reason_vllm.py: engine in the same process (keeps the MambaMolt patches)
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default=os.path.expanduser("data/ruler/nano9b"))
ap.add_argument("--limit", type=int, default=500)
ap.add_argument("--tag", required=True)
ap.add_argument("--system", default="none")
ap.add_argument("--out", default=os.path.expanduser("results/ruler_qwen"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
MOLT = os.environ.get("MOLT", "0") == "1"
if MOLT:
    molt = __import__(
        os.environ.get("MOLT_MOD") or ("molt_hr32" if os.environ.get("MOLT_HR") else "molt_vllm32")
    )
import vllm
from vllm import LLM, SamplingParams

llm = LLM(
    model=a.model,
    trust_remote_code=True,
    max_model_len=int(os.environ.get("MAXLEN", "24576")),
    max_num_seqs=int(os.environ.get("MAXB", "64")),
    gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.85")),
    enable_prefix_caching=False,
    seed=0,
    kv_cache_dtype=os.environ.get("KV_DTYPE", "int4_per_token_head"),
    mamba_ssm_cache_dtype="float16" if MOLT else "float32",
)
tok = llm.get_tokenizer()
T = ["niah_single_3", "niah_multikey_2", "niah_multivalue", "niah_multiquery"]
score = lambda p, refs: sum(1.0 for r in refs if r.lower() in p.lower()) / len(refs)
prompts, meta, lens = [], [], []
for t in T:
    for i, ex in enumerate(
        [json.loads(l) for l in open(os.path.join(a.data, t, "validation.jsonl"))][: a.limit]
    ):
        msgs = [{"role": "user", "content": ex["input"]}]
        msgs = ([] if a.system == 'none' else [{'role': 'system', 'content': a.system}]) + [
            mm for mm in msgs if mm.get('role') != 'system'
        ]
        txt = (
            tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            + ex["answer_prefix"]
        )
        ids = tok(txt, add_special_tokens=False).input_ids
        lens.append(len(ids))
        prompts.append({"prompt_token_ids": ids})
        meta.append((t, i, [str(x) for x in ex["outputs"]]))
print(
    f"[CFG] vLLM {vllm.__version__} | {a.tag} | molt={MOLT} {os.environ.get('MOLT_MOD', '')} | per task {a.limit} | "
    f"Qwen token length mean {sum(lens) / len(lens):.0f} max {max(lens)} | prompt tail {txt[-80:]!r}",
    flush=True,
)
t0 = time.time()
outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=128), use_tqdm=False)
res = {t: {} for t in T}
for (t, i, refs), o in zip(meta, outs):
    pred = re.sub(r"[\x00-\x1f]", "\n", o.outputs[0].text.strip()).strip()
    res[t][str(i)] = {"score": score(pred, refs), "refs": refs, "pred": pred}
json.dump(
    {
        "config": dict(
            vars(a), env={k: v for k, v in os.environ.items() if k.startswith(("MOLT", "KV_"))}
        ),
        "results": res,
    },
    open(os.path.join(a.out, f"{a.tag}.json"), "w"),
    indent=1,
)
per = {t: 100 * sum(v["score"] for v in res[t].values()) / len(res[t]) for t in T}
for v in [v for v in res["niah_multikey_2"].values() if v["score"] < 1][:2]:
    print(f"[MK2 wrong example] reference {v['refs']} | generated {v['pred'][:100]!r}", flush=True)
print(
    f"[DONE] {a.tag} "
    + " ".join(f"{t}:{v:.2f}" for t, v in per.items())
    + f" | avg {sum(per.values()) / 4:.2f} | n/task {a.limit} | {time.time() - t0:.0f}s",
    flush=True,
)
if MOLT and hasattr(molt, "stats"):
    print("[MOLT-STATS]", molt.stats(), flush=True)
