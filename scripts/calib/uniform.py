"""Uniform allocation in the format of an HRC allocation.

usage: uniform.py mamba|qwen HRC_JSON OUT_JSON
"""

import json, os, sys


def rep(x, r):
    if isinstance(x, dict):
        return {k: rep(v, r) for k, v in x.items()}
    if isinstance(x, list):
        return [rep(v, r) for v in x]
    return r if isinstance(x, int) else x


kind, src, dst = sys.argv[1:4]
if kind == "mamba":
    k4, k8 = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ("uni4", "uni8")
    a = json.load(open(src))
    v = a[next(iter(a))]
    json.dump({k4: rep(v, 4), k8: rep(v, 8)}, open(dst, "w"))
    print("saved", dst)
else:
    for b in (4, 8):
        a = json.load(open(f"{src}/b{b}/alloc_layer_cap15.json"))
        os.makedirs(f"{dst}/b{b}", exist_ok=True)
        json.dump({k: rep(v, b) for k, v in a.items()}, open(f"{dst}/b{b}/alloc_layer_cap15.json", "w"))
        print("saved", f"{dst}/b{b}")
