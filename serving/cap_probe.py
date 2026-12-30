"""Prints the maximum batch vLLM can hold: cap_probe.py MODEL TAG"""

import os, sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
model, tag = sys.argv[1], sys.argv[2]
E = os.environ.get
if os.environ.get("INT4_KV_FIX") == "1":
    import int4_kv_fix
if E("MOLT", "0") == "1":
    __import__(E("MOLT_MOD") or ("molt_hr32" if E("MOLT_HR") else "molt_vllm32"))
from vllm import LLM

kw = {}
if E("REPLAY") == "1":
    kw["use_replayssm"] = True
ML = int(E("MAX_LEN"))
NS = int(E("MAX_SEQS", "4096"))
llm = LLM(
    model=model,
    trust_remote_code=True,
    max_model_len=ML,
    max_num_seqs=NS,
    max_num_batched_tokens=int(E("MAX_BT", "16384")),
    gpu_memory_utilization=float(E("GPU_UTIL", "0.90")),
    enable_prefix_caching=False,
    seed=0,
    kv_cache_dtype=E("KV_DTYPE", "auto"),
    mamba_ssm_cache_dtype=E("SSM_DTYPE", "auto"),
    **kw,
)
print(f"[CAP] {tag} max_model_len={ML} max_num_seqs={NS} ok", flush=True)
