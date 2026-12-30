import numpy as np, os
d = np.load('nano_states_T2048.npz')
F = d['full'].astype(np.float32); L = d['full_layers']
print('layers', L.tolist(), 'T', int(d['T']))
nl, H, P, N = F.shape
e4 = np.zeros((nl, H)); fro = np.zeros((nl, H))
for i in range(nl):
    s2 = np.linalg.svd(F[i], compute_uv=False) ** 2
    e4[i] = s2[:, 4:].sum(1) / s2.sum(1); fro[i] = np.sqrt(s2.sum(1))
print('e4 median %.3e  25%% %.3e  75%% %.3e' % tuple(np.percentile(e4, [50, 25, 75])))
for i in range(nl): print(' layer', int(L[i]), 'e4 median %.3e' % np.median(e4[i]))
flat = e4.ravel(); order = np.argsort(flat)
out = {'layers': L, 'e4': e4, 'fro': fro, 'T': d['T'], 'u1': d['u1'], 'v1': d['v1']}
for q in [25, 50, 75, 90]:
    i, h = np.unravel_index(order[int(round(q / 100 * (len(flat) - 1)))], e4.shape)
    out[f'S_q{q}'] = F[i, h]; out[f'id_q{q}'] = np.array([int(L[i]), int(h)])
    print('q%d -> layer %d head %d  e4 %.3e  |S|_F %.3g' % (q, L[i], h, e4[i, h], fro[i, h]))
np.savez_compressed('state_map_pick.npz', **out)
print('saved state_map_pick.npz', os.path.getsize('state_map_pick.npz') // 1024, 'KiB')
