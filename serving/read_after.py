"""Row "Online incr. SVD" of Table 4: the output is read from the truncated factors."""

import torch


def install(dec, kind):
    assert dec.G == 1 and not dec.overlap and kind in ('mamba', 'gdn')
    base = dec.layer
    t = dec.t
    H, P, N = t.H, t.P, t.N
    from hr_store import get_s

    def factors(o, cache, idx):
        i = idx.long()
        RT = t.RT[o]
        n = i.numel()
        return (
            n,
            t.pack[o]['rows_h'],
            cache[i, : RT * P].float().view(n, RT, P),
            cache[i, RT * P : RT * (P + N)].float().view(n, RT, N),
            get_s(cache, i, RT * (P + N), RT),
        )

    def rd(o, cache, idx, c):  # c [n, H, N] -> U^T S V c, [n, H, P]
        n, rh, U, V, S = factors(o, cache, idx)
        return torch.zeros(n, H, P, device=cache.device).index_add_(
            1, rh, U * (S * (V * c[:, rh]).sum(-1))[..., None]
        )

    if kind == 'mamba':

        def layer(o, cache, idx, x, dt, db, A, D, B, C, out):
            base(o, cache, idx, x, dt, db, A, D, B, C, out)
            n = x.shape[0]
            c = C.float().reshape(n, -1, N)
            c = c.repeat_interleave(H // c.shape[1], 1)
            out.copy_(
                (rd(o, cache, idx, c) + D.float().reshape(H, -1)[:, :1] * x.float().reshape(n, H, P)).reshape(
                    n, -1
                )
            )

    else:

        def layer(o, cache, idx, qkv, a, b, Al, db, out):
            base(o, cache, idx, qkv, a, b, Al, db, out)
            n = qkv.shape[0]
            q = qkv[:, : dec.HK * N].float().reshape(n, dec.HK, N)
            q = (q / (q.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(H // dec.HK, 1)
            out.copy_((rd(o, cache, idx, q) * dec.scale).reshape(n, -1))

    dec.layer = layer
    print(f'[T4] output read from the truncated state ({kind}, G=1, overlap off)', flush=True)
    return dec
