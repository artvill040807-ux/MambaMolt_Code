"""Decode latency and throughput in vLLM (Fig. 5).

usage: bench_lat.py MODEL TAG
env: BATCHES, IN_LEN, WARM, STEPS, GPU_UTIL, KV_DTYPE, SSM_DTYPE, MOLT, MOLT_HR, MOLT_MOD, INT4_KV_FIX
"""

import os, sys, time, json

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
model, tag = sys.argv[1], sys.argv[2]
if os.environ.get("INT4_KV_FIX") == "1":
    import int4_kv_fix
MOLT = os.environ.get("MOLT", "0") == "1"
if MOLT:
    molt = __import__(
        os.environ.get("MOLT_MOD") or ("molt_hr32" if os.environ.get("MOLT_HR") else "molt_vllm32")
    )
import numpy as np, torch, vllm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

E = os.environ.get
BATCHES = [int(b) for b in E("BATCHES", "1,8,32,64").split(",")]
IN = int(E("IN_LEN", "2048"))
WARM = int(E("WARM", "16"))
STEPS = int(E("STEPS", "96"))
PROF = E("PROF") == "1"
PSTEPS = int(E("PSTEPS", "32")) if PROF else 0
STALL = int(E("STALL_STEPS", "32"))
TOPK = int(E("TOPK", "40"))
OUTD = E("OUTD", "logs/lat3x3")
os.makedirs(OUTD, exist_ok=True)
MAXB = max(BATCHES)
MAXBT = int(E("MAX_BT", "8192"))
GEN = WARM + STEPS + PSTEPS + STALL + MAXB * IN // MAXBT + 64
kw = {}
if E("REPLAY") == "1":
    kw["use_replayssm"] = True
GU = float(E("GPU_UTIL", "0.80"))
if E("CG_SIZES"):
    kw["compilation_config"] = {
        "cudagraph_capture_sizes": sorted({int(x) for x in E("CG_SIZES").split(",")})
    }  # CUDA graph capture sizes (include the measured batch)
llm = LLM(
    model=model,
    trust_remote_code=True,
    max_model_len=IN + GEN + 16,
    max_num_seqs=MAXB,
    max_num_batched_tokens=MAXBT,
    gpu_memory_utilization=GU,
    enable_prefix_caching=False,
    seed=0,
    kv_cache_dtype=E("KV_DTYPE", "auto"),
    mamba_ssm_cache_dtype=E("SSM_DTYPE", "auto"),
    **({"async_scheduling": True} if E("ASYNC") == "1" else {}),
    **kw,
)
eng = llm.llm_engine
cfg = dict(
    tag=tag,
    model=model,
    IN=IN,
    WARM=WARM,
    STEPS=STEPS,
    PSTEPS=PSTEPS,
    GEN=GEN,
    GPU_UTIL=GU,
    MAX_BT=MAXBT,
    KV=E("KV_DTYPE", "auto"),
    SSM=E("SSM_DTYPE", "auto"),
    REPLAY=E("REPLAY", "0"),
    env={k: v for k, v in os.environ.items() if k.startswith(("MOLT", "HR_", "VLLM_USE"))},
    vllm=vllm.__version__,
    torch=torch.__version__,
    gpu=torch.cuda.get_device_name(),
)
print("[CFG]", json.dumps(cfg, ensure_ascii=False), flush=True)
rng = np.random.default_rng(0)
out = dict(cfg=cfg, runs=[])


def prof_rows(pr):
    ev = [e for e in pr.key_averages() if e.device_time_total > 0]
    return sorted([[e.key, e.device_time_total / PSTEPS, e.count / PSTEPS] for e in ev], key=lambda r: -r[1])


for B in BATCHES:
    sp = SamplingParams(max_tokens=GEN, ignore_eos=True, temperature=0.0, detokenize=False)
    ids = (
        [f"{B}-{len(out['runs'])}-{i}" for i in range(B)]
        if os.environ.get("UNIQUE_REQ_IDS") == "1"
        else [f"{B}-{i}" for i in range(B)]
    )  # UNIQUE_REQ_IDS=1: repeated runs (prefill/TTFT)
    for i in ids:
        eng.add_request(i, TokensPrompt(prompt_token_ids=rng.integers(1000, 30000, IN).tolist()), sp)
    started, t0, idle = set(), time.perf_counter(), 0
    while len(started) < B:
        n0 = len(started)
        for o in eng.step():
            if len(o.outputs[0].token_ids) > 0:
                started.add(o.request_id)
        idle = idle + 1 if len(started) == n0 else 0
        if (idle >= STALL and len(started) > 0) or time.perf_counter() - t0 > 1800:
            break
    tp = time.perf_counter() - t0
    for _ in range(WARM):
        eng.step()
    torch.cuda.synchronize()
    t = time.perf_counter()
    act = 0
    for _ in range(STEPS):
        act += len(eng.step())
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / STEPS
    conc = act / STEPS
    rec = dict(B=B, started=len(started), conc=conc, ms_step=dt * 1e3, tok_s=conc / dt, prefill_s=tp)
    if PROF:
        from torch.profiler import profile, ProfilerActivity

        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            for _ in range(PSTEPS):
                eng.step()
            torch.cuda.synchronize()
        rows = prof_rows(pr)
        tot = sum(r[1] for r in rows)
        rec.update(gpu_us_step=tot, kernels=rows)
        print(
            f"[PROF] {tag} B={B} | GPU total {tot / 1000:.3f} ms/step (wall {dt * 1e3:.3f}) | {len(rows)} kernel types",
            flush=True,
        )
        for r in rows[:TOPK]:
            print(
                f"[PROF] {tag} B={B} {r[1]:9.1f} us {r[1] / tot * 100:5.1f}% | {r[2]:6.1f} calls | {r[0][:90]}",
                flush=True,
            )
    try:
        eng.abort_request(ids)
    except Exception:
        pass
    while eng.has_unfinished_requests():
        eng.step()
    out["runs"].append(rec)
    json.dump(out, open(f"{OUTD}/{tag}.json", "w"), ensure_ascii=False)
    print(
        f"[DEC] {tag} B={B:>4} | decode {dt * 1e3:8.3f} ms/step | {conc / dt:9.1f} tok/s | concurrent decodes {conc:6.1f} (started {len(started)}/{B}) | prefill {tp:6.1f}s",
        flush=True,
    )
if MOLT and hasattr(molt, "stats"):
    print("[MOLT-STATS]", molt.stats(), flush=True)
