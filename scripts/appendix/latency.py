"""Medians for scripts/appendix/hrc.sh: latency.py FOLDER CONFIG...   (decode latency)   or   latency.py FOLDER   (prefill)"""

import json, re, statistics as st, sys

d, names = sys.argv[1], sys.argv[2:]
if names:
    print("decode ms/step at batch 1, 64, 256 (median of the finished runs)")
    for n in names:
        v = {}
        for i in range(1, 10):
            try:
                text = open(f"{d}/{n}_run{i}.log", errors="ignore").read()
            except FileNotFoundError:
                continue
            for b, x in re.findall(r"B=\s*(\d+) \|.*?decode ms/step\s+([\d.]+)", text):
                v.setdefault(int(b), []).append(float(x))
        print(f"  {n:10s}" + "  ".join(f"{st.median(x):6.2f}" for _, x in sorted(v.items())) + f"   ({len(v.get(1, []))} runs)")
else:
    med = {}
    for n in ("dense", "r4"):
        t = {}
        for r in json.load(open(f"{d}/{n}.json"))["runs"]:
            t.setdefault(r["B"], []).append(r["prefill_s"] * 1000)
        med[n] = {b: st.median(x[1:]) for b, x in t.items()}
    for b, x in med["dense"].items():
        y = med["r4"][b]
        print(f"prefill 2K, batch {b}: {x:.0f} -> {y:.0f} ms (+{y - x:.0f} ms, +{100 * (y / x - 1):.1f}%)")
