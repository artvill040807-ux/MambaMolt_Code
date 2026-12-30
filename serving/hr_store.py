"""Storage of the factors.

MOLT_S32=1: Sigma in FP32. MOLT_SR=1: stochastic rounding of U and V to FP16 (MOLT_SR_SEED).
The random number is a hash of the value, its position, the token input and the seed.
"""

import os
import torch
import triton
import triton.language as tl

S32 = os.environ.get("MOLT_S32", "0") == "1"
SR = os.environ.get("MOLT_SR", "0") == "1"
SEED = int(os.environ.get("MOLT_SR_SEED", "0"))
assert 0 <= SEED < 2**16
SX = 2 if S32 else 1  # FP16 slots per singular value
_S32, _SR, _SX = tl.constexpr(int(S32)), tl.constexpr(int(SR)), tl.constexpr(SX)
_SEED = tl.constexpr(SEED * 32749 + 1)
print(
    f"[MOLT-STORE] Sigma {'FP32' if S32 else 'FP16'} | U V {'stochastic rounding, seed ' + str(SEED) if SR else 'nearest'}",
    flush=True,
)


@triton.jit
def load_s32(PT, i, mask):
    # integer pointer: as FP16, a half that looks like NaN could change its bits
    Q = PT.to(tl.pointer_type(tl.int16))
    a = tl.load(Q + 2 * i, mask=mask, other=0).to(tl.int32) & 0xFFFF
    b = tl.load(Q + 2 * i + 1, mask=mask, other=0).to(tl.int32)
    return (a | (b << 16)).to(tl.float32, bitcast=True)


@triton.jit
def store_s32(PT, i, x, mask):
    Q = PT.to(tl.pointer_type(tl.int16))
    b = x.to(tl.int32, bitcast=True)
    tl.store(Q + 2 * i, (b & 0xFFFF).to(tl.int16), mask=mask)
    tl.store(Q + 2 * i + 1, ((b >> 16) & 0xFFFF).to(tl.int16), mask=mask)


@triton.jit
def sr16(x, e, salt, w):
    """Stochastic rounding FP32 -> FP16: up or down with probability given by the distance"""
    b = x.to(tl.int32, bitcast=True)
    h = (b ^ w.to(tl.int32, bitcast=True)) + (e + salt * 65536 + _SEED) * -1640531527
    h = (h ^ ((h >> 15) & 0x1FFFF)) * -2048144789
    return ((b + ((h >> 19) & 0x1FFF)) & -8192).to(tl.float32, bitcast=True).to(tl.float16)


def put_s(cache16, idx, lo, S):
    """S [n, RT] -> cache16[idx, lo:lo + SX*RT]"""
    n, RT = S.shape
    cache16[idx, lo : lo + SX * RT] = S.float().contiguous().view(torch.float16) if S32 else S.half()


def get_s(cache16, idx, lo, RT):
    x = cache16[idx, lo : lo + SX * RT]
    return x.contiguous().view(torch.float32) if S32 else x.float()
