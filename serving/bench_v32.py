"""Answers and decode time per step at a fixed batch: bench_v32.py MODEL"""

import os, sys, time, re

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
model = sys.argv[1]
MOLT = os.environ.get("MOLT", "0") == "1"
if MOLT:
    molt = __import__(
        os.environ.get("MOLT_MOD") or ("molt_hr32" if os.environ.get("MOLT_HR") else "molt_vllm32")
    )
import numpy as np
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

BATCHES = [int(b) for b in os.environ.get("BATCHES", "1,8,32,64,128,256").split(",")]
IN = int(os.environ.get("IN_LEN", "128"))
OUT = int(os.environ.get("OUT_LEN", "512"))
KV = os.environ.get("KV_DTYPE", "auto")
REPLAY = os.environ.get("REPLAY", "0") == "1"
SSM = os.environ.get("SSM_DTYPE", "auto")
MAXB = max(BATCHES)
kw = dict(use_replayssm=True) if REPLAY else {}
llm = LLM(
    model=model,
    trust_remote_code=True,
    max_model_len=max(IN + OUT + 16, 2048),
    max_num_seqs=MAXB,
    max_num_batched_tokens=int(os.environ.get("MAX_BT", max(MAXB * IN, 8192))),
    gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.80")),
    enable_prefix_caching=False,
    seed=0,
    kv_cache_dtype=KV,
    mamba_ssm_cache_dtype=SSM,
    **kw,
)
tag = (
    f"{'MOLT' if MOLT else 'dense'} kv={KV} ssm={SSM} replayssm={REPLAY} "
    f"model={os.path.basename(model.rstrip('/'))}"
)

QUESTIONS = [
    ("What is 17*23 + 45?", "436"),
    ("Find the sum of all positive divisors of 36.", "91"),
    ("If 3x + 7 = 25, what is x?", "6"),
    ("What is the remainder when 2^10 is divided by 7?", "2"),
    ("How many ways can 5 distinct books be arranged on a shelf?", "120"),
    ("What is the least common multiple of 12 and 18?", "36"),
    ("A rectangle has perimeter 30 and length 9. What is its area?", "54"),
    ("Compute 1 + 2 + 3 + ... + 50.", "1275"),
]
convs = [
    [
        {"role": "system", "content": "/think"},
        {"role": "user", "content": q + " Put the final answer in \\boxed{}."},
    ]
    for q, _ in QUESTIONS
]
outs = llm.chat(convs, SamplingParams(max_tokens=1024, temperature=0.0), use_tqdm=False)
if os.environ.get("DUMP_TOK"):
    __import__("json").dump(
        [list(o.outputs[0].token_ids) for o in outs], open(os.environ["DUMP_TOK"], "w")
    )  # generated token ids, for output-equality checks
got = []
for o in outs:
    m = re.findall(r"\\boxed\{([^{}]*)\}", o.outputs[0].text)
    got.append(m[-1].strip() if m else None)
print(f"[ANS] {tag} correct {sum(g == a for g, (q, a) in zip(got, QUESTIONS))}/8 {got}", flush=True)

rng = np.random.default_rng(0)
print(f"[BENCH] {tag} IN={IN} OUT={OUT}", flush=True)
for B in BATCHES:
    prompts = [TokensPrompt(prompt_token_ids=rng.integers(1000, 30000, IN).tolist()) for _ in range(B)]
    llm.generate(prompts, SamplingParams(max_tokens=16, ignore_eos=True, temperature=0.0), use_tqdm=False)
    t_pref = time.time()
    llm.generate(prompts, SamplingParams(max_tokens=1, ignore_eos=True, temperature=0.0), use_tqdm=False)
    t_pref = time.time() - t_pref
    torch.cuda.synchronize()
    t = time.time()
    llm.generate(prompts, SamplingParams(max_tokens=OUT, ignore_eos=True, temperature=0.0), use_tqdm=False)
    dt = time.time() - t
    print(
        f"[BENCH] {tag} B={B:>4} | total {dt:7.2f}s | out tok/s {B * OUT / dt:9.1f} | "
        f"decode ms/step {(dt - t_pref) / (OUT - 1) * 1000:7.3f} (prefill+1tok {t_pref:.2f}s)",
        flush=True,
    )
if MOLT:
    print("[MOLT-STATS]", molt.stats(), flush=True)
