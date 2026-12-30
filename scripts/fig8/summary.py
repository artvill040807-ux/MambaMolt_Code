"""Numbers in App. A.2 from the Figure 8 outputs.

usage: summary.py results/fig8
"""

import glob, os, re, sys
import numpy as np

d = sys.argv[1]
h = np.load(f"{d}/stale_heads.npz")
keys = {
    tuple(map(int, re.match(r"OVH_a(\d+)_k(\d+)", x).groups())): x for x in h.files if x.startswith("OVH_")
}
print("(a) head instances: overlap with the rank-k basis from `age` tokens earlier")
print(f"{'age':>4} | k=4: >=90%   <50%   median | k=1 median   (n per age)")
for a in sorted({a for a, _ in keys}):
    o4 = h[keys[(a, 4)]].astype(np.float64).ravel()
    o1 = h[keys[(a, 1)]].astype(np.float64).ravel()
    if o4.max() > 1.5:
        o4, o1 = o4 / 100, o1 / 100
    print(
        f"{a:4d} | {100*(o4 >= 0.9).mean():9.1f}% {100*(o4 < 0.5).mean():5.1f}% {100*np.median(o4):7.2f}% | {100*np.median(o1):8.2f}%   ({o4.size})"
    )
print("(b) relative state error (%) at decode positions")
for f in sorted(glob.glob(f"{d}/cmp*.log")):
    print(f"  {os.path.basename(f)}")
    for line in open(f, errors="ignore"):
        if line.startswith("[CMP]  "):
            print("  " + line.rstrip()[6:])
