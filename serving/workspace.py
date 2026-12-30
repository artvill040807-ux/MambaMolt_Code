"""Working memory of the MambaMolt decoder for 4,096 requests (App. D.3), without the stored factors. Nano, allocation from MOLT_HR."""

import json, os
import torch
import hr_dec

path, key = os.environ["MOLT_HR"].rsplit("#", 1)
d = json.load(open(path))[key]
tables = hr_dec.HRTables([list(map(int, d[a])) for a in sorted(d, key=int)], H=128, P=80, N=128)
before = torch.cuda.memory_allocated()
dec = hr_dec.HRGroupDecoder(tables, 4096, G=6, overlap=True, NG=8)
used = torch.cuda.memory_allocated() - before
sets = {q: round(b.numel() * b.element_size() / 2**20, 1) for q, b in dec.bufs[0].items() if torch.is_tensor(b)}
print(f"[WS] {used / 2**20:.1f} MiB = {used / 2**30:.2f} GiB | {len(dec.bufs)} buffer sets, MiB per set {sets}", flush=True)
