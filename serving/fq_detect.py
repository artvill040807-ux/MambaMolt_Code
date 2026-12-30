"""Lists the matrices of a fake-quantized checkpoint that hold NVFP4 values.

usage: fq_detect.py SRC OUT_JSON
"""

import os, sys, json, re, collections, torch

os.environ.setdefault("WQ", "nvfp4")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import quant_backbone as QB
from safetensors import safe_open

src, out = sys.argv[1], sys.argv[2]
wmap = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
print("[DET] EXCLUDE =", QB.EXCLUDE, flush=True)
res, summ = {}, collections.defaultdict(lambda: [0, 0, 0])
for sh in sorted(set(wmap.values())):
    with safe_open(f"{src}/{sh}", "pt", device="cuda") as f:
        for k in f.keys():
            w = f.get_tensor(k)
            if w.ndim < 2 or not w.is_floating_point():
                continue
            same = bool(torch.equal(QB.qdq_nvfp4(w.float()).to(w.dtype), w))
            rule = not any(e in k for e in QB.EXCLUDE)
            res[k] = same
            s = summ[re.sub(r"\.\d+\.", ".N.", k)]
            s[0] += 1
            s[1] += same
            s[2] += rule
json.dump(res, open(out, "w"), indent=1)
print("[DET] pattern | n | already NVFP4 (unchanged by qdq) | quantized under EXCLUDE")
for k, (n, a, r) in sorted(summ.items()):
    print(f"[DET] {k} | {n} | {a} | {r}")
