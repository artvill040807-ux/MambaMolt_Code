import numpy as np, os
d = np.load('writes_L13_T2048_K64.npz')
S0, ST, a, u, b = [d[k].astype(np.float64) for k in ['S0', 'ST', 'a', 'u', 'b']]
K, H, P = u.shape; G = b.shape[1]; bh = np.repeat(b, H // G, axis=1)
cu, cb, sh, e1 = [], [], [], []
for h in range(H):
    U, s, Vt = np.linalg.svd(ST[h]); e1.append(s[0]**2 / (s**2).sum())
    cu.append(np.median(np.abs(u[:, h] @ U[:, 0]) / np.linalg.norm(u[:, h], axis=1)))
    cb.append(np.median(np.abs(bh[:, h] @ Vt[0]) / np.linalg.norm(bh[:, h], axis=1)))
    sh.append(np.linalg.norm(ST[h] - np.prod(a[:, h]) * S0[h])**2 / np.linalg.norm(ST[h])**2)
q = lambda x: '%.3f / %.3f / %.3f' % tuple(np.percentile(x, [25, 50, 75]))
print('all 128 heads (25/50/75%)')
print(' top-1 energy of S_T       ', q(e1))
print(' |cos(u_t, u1)| median/head', q(cu))
print(' |cos(b_t, v1)| median/head', q(cb))
print(' energy share of last 64   ', q(sh))
print(' head 111: cos u %.3f  cos b %.3f  share %.3f  prod a %.3g' % (cu[111], cb[111], sh[111], np.prod(a[:, 111])))
hs = [111, 9]
np.savez_compressed('writes_L13_h111_h9.npz', heads=np.array(hs), S0=d['S0'][hs], ST=d['ST'][hs], a=d['a'][:, hs],
                    u=d['u'][:, hs], b=d['b'][:, [h // (H // G) for h in hs]], cu=np.array(cu), cb=np.array(cb),
                    sh=np.array(sh), e1=np.array(e1))
print('saved writes_L13_h111_h9.npz', os.path.getsize('writes_L13_h111_h9.npz') // 1024, 'KiB')
