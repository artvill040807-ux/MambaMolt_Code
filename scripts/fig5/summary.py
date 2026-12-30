"""Numbers of Figure 5 from the finished runs: summary.py results/fig5/<model>"""

import glob, json, os, re, sys

O = sys.argv[1].rstrip("/")
STATE = r"_selective_scan_update_kernel|fused_recurrent_gated_delta_rule|hr_|_pk_kernel"
ORDER = ["dense", "dense16", "r8", "r4", "r2"]


def runs(panel, length):
    out = {}
    for f in glob.glob(f"{O}/{panel}/{length}/*.json"):
        name = os.path.basename(f)[:-5]
        if os.path.exists(f[:-5] + ".log"):
            for r in json.load(open(f))["runs"]:
                out[name, r["B"]] = r
    return out


def state(r):
    return sum(us for name, us, _ in r["kernels"] if re.search(STATE, name)) / 1000


A = runs("a", "2k")
if A:
    print("(a) state kernel time, ms per decode step, 2K")
    for m in ORDER:
        v = sorted((b, state(r)) for (n, b), r in A.items() if n.split("_")[0] == m)
        if v:
            print(f"  {m:8s}" + "  ".join(f"B={b}: {x:.3f}" for b, x in v))
S = {n.split("_")[0]: state(r) for (n, _), r in runs("b", "2k").items() if n.endswith("_state")}
for length in ("2k", "8k"):
    B = {(n, b): r for (n, b), r in runs("b", length).items() if not n.endswith("_state")}
    if B:
        print(f"(b) decode step, {length}: total ms (state ms; MambaMolt: 2K run without overlap)")
        for (m, b), r in sorted(B.items(), key=lambda x: ORDER.index(x[0][0])):
            s = S.get(m) if m[0] == "r" else state(r)
            print(f"  {m:8s}B={b}: {r['ms_step']:.2f}" + (f" ({s:.2f})" if s is not None else ""))
for length in ("2k", "8k"):
    C = runs("c", length)
    if C:
        print(f"(c) throughput, {length}: tok/s (requests decoding at once)")
        for m in ORDER:
            v = sorted((b, r["tok_s"], r["conc"]) for (n, b), r in C.items() if n.split("_")[0] == m)
            if v:
                print(f"  {m:8s}" + "  ".join(f"{t:.0f} ({c:.0f})" for _, t, c in v))
