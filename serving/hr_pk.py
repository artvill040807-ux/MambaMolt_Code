"""The product P k of RWT in one kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pk_kernel(
    QKV,
    sq,
    PC,
    OUT,
    B,
    HK: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # matrix product over N in chunks of BK
    g = tl.program_id(0)
    mb = tl.program_id(1)
    cn = tl.program_id(2)
    rm = mb * BM + tl.arange(0, BM)
    cols = cn * BN + tl.arange(0, BN)
    ok = rm[:, None] < B
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in tl.static_range(0, N, BK):
        kk = k0 + tl.arange(0, BK)
        a = tl.load(QKV + rm[:, None] * sq + HK * N + g * N + kk[None, :], mask=ok, other=0.0).to(tl.float32)
        w = tl.load(PC + (g * N + kk[:, None]) * (HPG * N) + cols[None, :])
        acc += tl.dot(a, w, input_precision="ieee")
    tl.store(OUT + (g * B + rm[:, None]) * (HPG * N) + cols[None, :], acc, mask=ok)


def pk_fused(qkv, pc, HK, N, HPG, out=None, BM=16, BN=64, BK=32, num_warps=4):
    """qkv [B, >= 2*HK*N], pc [HK, N, HPG*N] -> [HK, B, HPG*N]"""
    B = qkv.shape[0]
    assert qkv.stride(1) == 1 and pc.is_contiguous() and (HPG * N) % BN == 0
    if out is None:
        out = torch.empty(HK, B, HPG * N, device=qkv.device, dtype=torch.float32)
    grid = (HK, triton.cdiv(B, BM), HPG * N // BN)
    _pk_kernel[grid](
        qkv, qkv.stride(0), pc, out, B, HK=HK, N=N, HPG=HPG, BM=BM, BN=BN, BK=BK, num_warps=num_warps
    )
    return out
