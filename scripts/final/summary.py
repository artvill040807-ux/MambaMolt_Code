"""Prints the finished numbers of one table: summary.py RESULTS/tableN tableN"""

import glob, json, os, re, statistics as st, sys

D, T = sys.argv[1:3]
if T in ('table3', 'aime26'):
    for m in sorted(os.listdir(D)) if os.path.isdir(D) else []:
        for r in ('dense', 'r8', 'r4', 'r2'):
            out = []
            a3 = []
            for t in ('math500', 'gpqa', 'minerva', 'aime25') if T == 'table3' else ('aime26',):
                R = {}
                for f in glob.glob(f'{D}/{m}/{r}_{t}.json') + glob.glob(f'{D}/{m}/{r}_{t}_s*.json'):
                    R.update(json.load(open(f))['results'])
                if not R:
                    continue
                s = {}
                for k, v in R.items():
                    s.setdefault(k.split('_')[1], []).append(
                        bool(v['ok']) and v['stop'] != 'max_tokens'
                    )  # an answer cut at the length limit is wrong
                a = [100 * sum(v) / len(v) for v in s.values()]
                n = len(R)
                cut = sum(v['stop'] == 'max_tokens' for v in R.values())
                a3 += [a] if T == 'table3' and t != 'aime25' else []
                out.append(
                    f"{t} {st.mean(a):.2f}{f' ±{st.stdev(a):.2f}' if len(a) > 1 else ''} ({len(a)} seeds, cut {cut}/{n}, {sum(v['tokens'] for v in R.values()) / n / 1e3:.1f}k tokens)"
                )
            if len(a3) == 3 and len({len(a) for a in a3}) == 1:
                s = [st.mean(x) for x in zip(*a3)]
                out.append(f"average {st.mean(s):.2f}{f' ±{st.stdev(s):.2f}' if len(s) > 1 else ''}")
            if out:
                print(m, r, '|', ' | '.join(out))
    sys.exit()
L, U = {}, {}
for f in sorted(glob.glob(f'{D}/*/*.log')):
    x = open(f, errors='ignore').read()
    m, n = f.split('/')[-2], os.path.basename(f)[:-4]
    if '_latency_' in n:
        for w, b, v in re.findall(r'^\[PART\] (\w+) B=(\d+) ms ([\d.]+)', x, re.M):
            U.setdefault((m, w, int(b)), []).append(float(v))
        for b, v in re.findall(r'B=\s*(\d+) \|.*?decode ms/step\s+([\d.]+)', x):
            L.setdefault((m, n.split('_latency')[0]), {}).setdefault(int(b), []).append(float(v))
        continue
    if '[STOP] nan/inf' in x:
        print(m, n, '| nan/inf')
        continue
    a = (
        re.findall(r'^\[KL\] \S+ KL ([\d.]+|nan)', x, re.M)
        or re.findall(r'QPPL-DONE\].* ppl ([\d.]+|nan)', x)
        or re.findall(r'^\[RESULT\].*PPL ([\d.]+|nan)', x, re.M)
        or re.findall(r'PPL@1K\.\.\d+K: ([^|\n]+)', x)
        or re.findall(r'^\[RESULT\].*', x, re.M)
    )
    if T in ('table2', 'table16'):
        v = [
            float(z)
            for z in re.findall(r'niah_\w+:([\d.]+)', (re.findall(r'^\[DONE\].*', x, re.M) or [''])[-1])
        ]
        a = (
            [' / '.join(f'{z:.2f}' for z in v) + f' | average {sum(v) / len(v):.2f}']
            if v
            else re.findall(r'^\[DONE\].*', x, re.M)
        )
    print(m, n, '|', a[-1].split()[-1] if a and T not in ('table2', 'table16') else (a or ['?'])[-1])
for (m, r), v in L.items():
    print(
        m,
        r,
        '| latency ms/step',
        ' / '.join(f'B={b} {st.median(z):.2f}' for b, z in sorted(v.items())),
        f'| median of {min(map(len, v.values()))} runs',
    )
for m in sorted({m for m, _ in L}):  # estimate: dense FP16 decode step - dense update + this update
    d = L.get((m, 'dense16'), {})
    for w, n in (('incr', 'online'), ('full', 'fullsvd')):
        e = {
            b: st.median(d[b]) - st.median(U[m, 'dense', b]) + st.median(U[m, w, b])
            for b in sorted(d)
            if (m, w, b) in U and (m, 'dense', b) in U
        }
        if e:
            print(m, n, '| latency ms/step (estimated)', ' / '.join(f'B={b} {v:.2f}' for b, v in e.items()))
