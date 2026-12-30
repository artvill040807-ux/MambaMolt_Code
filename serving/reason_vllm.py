"""Reasoning evaluation in vLLM."""

import os, sys, re, json, time, ast, random, types, inspect, glob, argparse

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
model, task, tag = sys.argv[1], sys.argv[2], sys.argv[3]
MKEY = os.environ.get("MKEY", "nemotron8b_r")
NS = int(os.environ.get("NSAMP", "4" if task == "gpqa" else "1"))
S0 = int(os.environ.get("SAMP0", "0"))  # first sample index (seed = i + 1000*s)
MOLT = os.environ.get("MOLT", "0") == "1"
if MOLT:
    molt = __import__(
        os.environ.get("MOLT_MOD") or ("molt_hr32" if os.environ.get("MOLT_HR") else "molt_vllm32")
    )

import reason_tasks

ns = vars(reason_tasks)
last_boxed, load_task = ns["last_boxed"], ns["load_task"]
argsname = "a"  # name of the argparse-defaults namespace in reason_tasks (fallback argument of load_task)
print(
    f"[LIB] load_task{inspect.signature(load_task)} | functions: {sorted(k for k, v in ns.items() if inspect.isfunction(v))}",
    flush=True,
)


def scorer(task):
    names = [k for k, v in ns.items() if inspect.isfunction(v) and "correct" in k]
    for k in [f"correct_{task}"] + [
        k for k in names if task in k or (task == "gpqa" and re.search("choice|letter|mc|gpqa", k))
    ]:
        if k in ns:
            return k, ns[k]
    if task == "gpqa":
        nm = ns.get("norm", lambda s: str(s).strip())
        return "letter-equal", lambda p, g: p is not None and nm(str(p)).strip().upper().strip("()") == nm(
            str(g)
        ).strip().upper().strip("()")
    return "correct_math", ns["correct_math"]


if task in ("aime25", "aime26"):  # AIME: the MATH-500 prompt
    _orig = load_task

    def load_task(t, *x):
        from datasets import load_dataset

        try:
            mr = _orig("math500", *x)
        except TypeError:
            mr = _orig("math500", ns.get(argsname or "a"))
        q0 = (
            mr[0][0]
            if not isinstance(mr[0], dict)
            else (mr[0].get("q") or mr[0].get("prompt") or mr[0].get("question"))
        )
        p0 = next(p for p in load_dataset("HuggingFaceH4/MATH-500", split="test")["problem"] if p in q0)
        tmpl = q0.replace(p0, "\x00")
        d = (
            load_dataset("MathArena/aime_2025", split="train")
            if task == "aime25"
            else load_dataset("math-ai/aime26", split="test")
        )
        return [
            (tmpl.replace("\x00", r["problem"]), str(int(r["answer"])), {"i": i}) for i, r in enumerate(d)
        ]


try:
    rows = load_task(task)
except TypeError:
    rows = load_task(task, ns.get(argsname or "a"))
norm_rows = []
for it in rows:
    if isinstance(it, dict):
        q = it.get("q") or it.get("prompt") or it.get("question")
        g = it.get("gold", it.get("answer"))
        meta = {k: v for k, v in it.items() if k not in ("q", "prompt", "question", "gold", "answer")}
    else:
        q, g, meta = it[0], it[1], (it[2] if len(it) > 2 and isinstance(it[2], dict) else {})
    norm_rows.append((q, str(g), meta))
if os.environ.get("PSTYLE") == "nemo" and task != "gpqa":  # NeMo-Skills math template
    _T = ns.get("TAIL", "")
    _n = sum(_T in q for q, _, _ in norm_rows)
    norm_rows = [
        (
            "Solve the following math problem. Make sure to put the answer (and only answer) inside \\boxed{}.\n\n"
            + q.replace("\n" + _T, "").replace(_T, "").strip(),
            g,
            m,
        )
        for q, g, m in norm_rows
    ]
    print(f"[PSTYLE] nemo | TAIL removed {_n}/{len(norm_rows)} | e.g. {norm_rows[0][0][:160]!r}", flush=True)
if (
    os.environ.get("PSTYLE") == "nemo" and task == "gpqa" and os.environ.get("GPQA_STYLE") == "boxed"
):  # NeMo-Skills generic/general-boxed (reproduces the official Nano v2 setup)
    _T = ns.get("TAIL_MC", "")
    _n = sum(_T in q for q, _, _ in norm_rows)
    norm_rows = [
        (
            "Solve the following problem. Make sure to put the answer (and only answer) inside \\boxed{}.\n\n"
            + q.replace("\n" + _T, "").replace(_T, "").strip(),
            g,
            m,
        )
        for q, g, m in norm_rows
    ]
    print(
        f"[PSTYLE] nemo general-boxed | TAIL_MC removed {_n}/{len(norm_rows)} | e.g. {norm_rows[0][0][:200]!r}",
        flush=True,
    )
elif os.environ.get("PSTYLE") == "nemo" and task == "gpqa":  # NeMo-Skills eval/aai/mcq-4choices
    _T = ns.get("TAIL_MC", "")
    _n = sum(_T in q for q, _, _ in norm_rows)
    norm_rows = [
        (
            "Answer the following multiple choice question. The last line of your response should be in the following format: "
            "'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n" + q.replace("\n" + _T, "").replace(_T, "").strip(),
            g,
            m,
        )
        for q, g, m in norm_rows
    ]
    print(
        f"[PSTYLE] nemo mcq-4choices | TAIL_MC removed {_n}/{len(norm_rows)} | e.g. {norm_rows[0][0][:160]!r}",
        flush=True,
    )
LIMIT = int(os.environ.get("LIMIT", "0"))
rows = norm_rows[:LIMIT] if LIMIT else norm_rows
UT = os.environ.get("USER_TMPL_FILE")
if UT:  # another harness's instructions: drop our TAIL and put the original problem in {problem}
    UT = open(UT).read()
    rows = [
        (UT.replace("{problem}", re.split(r"\n+Please reason step by step", q)[0].strip()), g, m)
        for q, g, m in rows
    ]
    print(f"[TMPL] {os.environ['USER_TMPL_FILE']} | first prompt: {rows[0][0][:300]!r}", flush=True)
sname, correct = scorer(task)
SYS = os.environ.get("M500_SYS", "{'reasoning': True}")


def answer_of(text):
    return text.split("</think>")[-1] if "</think>" in text else text


# [CHECK] against an HF result of the same model and task
ref = next(
    (
        f
        for m in ("d32", "r8", "hr4")
        for f in glob.glob(os.path.expanduser(f"results/reason_it/{MKEY}/{m}_{task}.json"))
    ),
    None,
)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

kw = {}
if os.environ.get("MOE_BACKEND"):
    kw["moe_backend"] = os.environ["MOE_BACKEND"]  # H-Tiny: triton (FlashInfer MoE JIT fails on SM12x)
MAXNEW = int(os.environ.get("MAXNEW", "32768"))
llm = LLM(
    model=model,
    trust_remote_code=True,
    max_model_len=MAXNEW + 2048,
    max_num_seqs=int(os.environ.get("MAXB", "256")),
    max_num_batched_tokens=int(os.environ.get("MAXTOK_BATCH", "65536")),
    gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.85")),
    enable_prefix_caching=False,
    seed=0,
    kv_cache_dtype=os.environ.get("KV_DTYPE", "int4_per_token_head"),
    mamba_ssm_cache_dtype=os.environ.get("MOLT_SSM_DTYPE") or ("float16" if MOLT else "float32"),
    enforce_eager=os.environ.get("ENFORCE_EAGER", "0") == "1",
    **kw,
)
tok = llm.get_tokenizer()
ids = []
for q, _, _ in rows:
    msgs = ([] if SYS == "none" else [{"role": "system", "content": SYS}]) + [{"role": "user", "content": q}]
    ids.append(
        tok(
            tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        ).input_ids
    )
if ref:
    R = json.load(open(ref))["results"]
    agree = sum(
        bool(correct(last_boxed(answer_of(v["text"])), v["gold"])) == bool(v["ok"]) for v in R.values()
    )
    same_p = [
        len(ids[int(k.split("_")[0])]) == v.get("prompt_tokens")
        for k, v in R.items()
        if int(k.split("_")[0]) < len(ids)
    ]
    gold_ok = [
        rows[int(k.split("_")[0])][1] == str(v["gold"])
        for k, v in R.items()
        if int(k.split("_")[0]) < len(rows)
    ]
    print(
        f"[CHECK] {task} vs {os.path.basename(ref)} | rescoring agrees {agree}/{len(R)} | prompt tokens equal "
        f"{sum(same_p)}/{len(same_p)} | gold equal {sum(gold_ok)}/{len(gold_ok)} | scorer {sname}",
        flush=True,
    )
else:
    print(f"[CHECK] {task}: no HF result for {MKEY} -> skipped | scorer {sname}", flush=True)
print(
    f"[REASON] {tag} | {task} n={len(rows)} x {NS} samples | system {SYS!r} | molt={MOLT} | prompt tail {tok.decode(ids[0][-40:])!r}",
    flush=True,
)

prompts = [TokensPrompt(prompt_token_ids=ids[i]) for s in range(S0, S0 + NS) for i in range(len(rows))]
SP_KW = dict(
    temperature=float(os.environ.get("TEMP", "0.6")),
    top_p=float(os.environ.get("TOP_P", "0.95")),
    top_k=int(os.environ.get("TOP_K", "-1")),
    min_p=float(os.environ.get("MIN_P", "0")),
    presence_penalty=float(os.environ.get("PRES_PEN", "0")),
)  # model-recommended sampling (Qwen3.5: 1.0/0.95/20/0/1.5)
sps = [
    SamplingParams(**SP_KW, max_tokens=MAXNEW, seed=i + 1000 * s, skip_special_tokens=False)
    for s in range(S0, S0 + NS)
    for i in range(len(rows))
]
t0 = time.time()
outs = llm.generate(prompts, sps, use_tqdm=True)
dt = time.time() - t0
Res = {}
for j, o in enumerate(outs):
    s, i = divmod(j, len(rows))
    s += S0
    q, gold, meta = rows[i]
    gen = list(o.outputs[0].token_ids)
    text = tok.decode(gen, skip_special_tokens=False)
    pred = last_boxed(answer_of(text))
    Res[f"{i}_{s}"] = {
        "gold": gold,
        "pred": pred,
        "ok": (
            bool(ns["letter"](pred, answer_of(text)) == gold) if task == "gpqa" else bool(correct(pred, gold))
        ),
        "tokens": len(gen),
        "stop": "max_tokens" if o.outputs[0].finish_reason == "length" else "eos",
        "think_closed": "</think>" in text,
        "prompt_tokens": len(o.prompt_token_ids),
        **{k: v for k, v in meta.items() if isinstance(v, (str, int, float))},
        "text": text,
    }
acc = [100 * sum(Res[f"{i}_{s}"]["ok"] for i in range(len(rows))) / len(rows) for s in range(S0, S0 + NS)]
ntok = sum(v["tokens"] for v in Res.values())
os.makedirs("logs", exist_ok=True)
json.dump(
    {
        "config": {
            "engine": "vllm-" + __import__("vllm").__version__,
            "tag": tag,
            "task": task,
            "mkey": MKEY,
            "molt": MOLT,
            "molt_rank": os.environ.get("MOLT_RANK", "8") if MOLT else None,
            "molt_hr": os.environ.get("MOLT_HR"),
            "molt_mod": os.environ.get("MOLT_MOD"),
            "system": SYS,
            "sampling": SP_KW,
            "max_new_tokens": MAXNEW,
            "n": len(rows),
            "samples": NS,
            "acc_per_sample": acc,
            "scorer": sname,
            "time_s": dt,
        },
        "results": Res,
    },
    open(f"logs/reason_{tag}_{task}.json", "w"),
)
print(
    f"[DONE] {tag} {task} acc avg@{NS} {sum(acc) / NS:.2f}% (per sample {[round(a, 1) for a in acc]}) | mean tok {ntok / len(Res):.0f} | "
    f"truncated {sum(v['stop'] == 'max_tokens' for v in Res.values())} | {dt:.0f}s | out tok/s {ntok / dt:.0f}",
    flush=True,
)
if MOLT:
    print("[MOLT-STATS]", molt.stats(), flush=True)
