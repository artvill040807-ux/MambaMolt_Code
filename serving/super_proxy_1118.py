"""Makes the HRC allocation of Nemotron 3 Super from the Nemotron-H 8B one (speed runs only).

The r4 allocation file only gives the layer and head layout; every rank in it is replaced.
usage, from the repository root: python serving/super_proxy_1118.py
"""

import json, os, sys, copy, statistics as S

R = os.path.expanduser('results')
src = json.load(open(f'{R}/sweep/shed_nemotron8b_r.json'))
tpl = json.load(open(f'{R}/super_proxy/alloc_shed_proxy_c15.json'))['super_shed4']


def find(v):
    if isinstance(v, dict):
        ks = [k for k in v if str(k).lstrip('-').isdigit()]
        if len(ks) >= 8:
            return v, sorted(ks, key=int)
        for x in v.values():
            if isinstance(x, (dict, list)):
                r = find(x)
                if r:
                    return r
    if isinstance(v, list) and len(v) >= 8 and all(isinstance(x, (list, dict)) for x in v):
        return v, list(range(len(v)))
    return None


def leaves(x):
    if isinstance(x, bool):
        return []
    if isinstance(x, (int, float)):
        return [x]
    if isinstance(x, dict):
        return [y for v in x.values() for y in leaves(v)]
    if isinstance(x, list):
        return [y for v in x for y in leaves(v)]
    return []


t = find(tpl)
if not t:
    sys.exit(f"[PROXY] FAIL: unknown template structure: {str(tpl)[:300]}")
out = {}
for b in ('shed4', 'shed8'):
    s = find(src[b])
    if not s:
        sys.exit(f"[PROXY] FAIL: unknown 8B {b} structure: {str(src[b])[:300]}")
    sc, sk = s
    new = copy.deepcopy(tpl)
    nc, nk = find(new)
    for i, k in enumerate(nk):
        val = copy.deepcopy(sc[sk[i * len(sk) // len(nk)]])
        if len(leaves(val)) != len(leaves(nc[k])):
            sys.exit(
                f"[PROXY] FAIL: heads per layer differ 8B {len(leaves(val))} vs Super {len(leaves(nc[k]))}"
            )
        nc[k] = val
    out['super_' + b] = new
    print(
        f"[PROXY] {b}: 8B {len(sk)} layers -> Super {len(nk)} layers, mean rank 8B {S.mean(leaves(src[b])):.3f} / Super {S.mean(leaves(new)):.3f}"
    )
json.dump(out, open(f'{R}/super_proxy/alloc_shed_proxy_1118.json', 'w'))
print("[PROXY] OK ->", f'{R}/super_proxy/alloc_shed_proxy_1118.json')
