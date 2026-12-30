"""Kernels for per-head ranks. The ranks of all heads are packed in one cache slot."""

import os
import os, json
import torch
import triton
import triton.language as tl
from hr_store import _S32, load_s32
import cupy as cp
import sys

SRC = os.path.expanduser(
    os.environ.get("MOLT_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
from trunc_k123 import _cp_stream

JAC_SRC = r'''
template<int N, int SW>
__global__ void hr_jac(const float* __restrict__ W, float* __restrict__ Uc, float* __restrict__ Rm,
                       float* __restrict__ Sv, const int M, const int ST) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  float A[N * N], V[N * N];
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int j = 0; j < N; ++j) { A[i * N + j] = W[(size_t)(i * N + j) * ST + m]; V[i * N + j] = (i == j) ? 1.f : 0.f; }
#pragma unroll 1
  for (int s = 0; s < SW; ++s) {
#pragma unroll
    for (int p = 0; p < N - 1; ++p) {
#pragma unroll
      for (int q = p + 1; q < N; ++q) {
        float al = 0.f, be = 0.f, ga = 0.f;
#pragma unroll
        for (int i = 0; i < N; ++i) { const float a = A[i * N + p], b = A[i * N + q]; al += a * a; be += b * b; ga += a * b; }
        if (fabsf(ga) > 1e-7f * sqrtf(al * be) && fabsf(ga) > 1e-35f) {
          const float zeta = (be - al) / (2.f * ga);
          const float t = copysignf(1.f, zeta) / (fabsf(zeta) + sqrtf(1.f + zeta * zeta));
          const float c = rsqrtf(1.f + t * t), sn = c * t;
#pragma unroll
          for (int i = 0; i < N; ++i) { const float a = A[i * N + p], b = A[i * N + q]; A[i * N + p] = c * a - sn * b; A[i * N + q] = sn * a + c * b; }
#pragma unroll
          for (int i = 0; i < N; ++i) { const float a = V[i * N + p], b = V[i * N + q]; V[i * N + p] = c * a - sn * b; V[i * N + q] = sn * a + c * b; }
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) s += A[i * N + j] * A[i * N + j];
    s = sqrtf(s);
    const float inv = s > 0.f ? 1.f / s : 0.f;
    Sv[(size_t)j * ST + m] = s;
#pragma unroll
    for (int i = 0; i < N; ++i) { Uc[(size_t)(i * N + j) * ST + m] = A[i * N + j] * inv; Rm[(size_t)(i * N + j) * ST + m] = V[i * N + j]; }
  }
}
'''

JACW_SRC = r'''
__constant__ int PART[15 * 16];
template<int SW>
__global__ void hr_jac16w(const float* __restrict__ W, float* __restrict__ Uc, float* __restrict__ Rm,
                          float* __restrict__ Sv, const int M, const int ST, const int NV) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = tid >> 4, j = threadIdx.x & 15, half = threadIdx.x & 16;
  const bool live = m < M;
  float a[16], v[16], b[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    a[i] = (live && i < NV && j < NV) ? W[(size_t)(i * NV + j) * ST + m] : 0.f;
    v[i] = (i == j) ? 1.f : 0.f;
  }
#pragma unroll 1
  for (int s = 0; s < SW; ++s) {
#pragma unroll 1
    for (int r = 0; r < 15; ++r) {
      const int pq = PART[r * 16 + j];
      const int src = half | pq;
      float al = 0.f, be = 0.f, ga = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        b[i] = __shfl_sync(0xffffffffu, a[i], src);
        al += a[i] * a[i]; be += b[i] * b[i]; ga += a[i] * b[i];
      }
      const bool lo = j < pq;
      const float alo = lo ? al : be, ahi = lo ? be : al;
      float c = 1.f, sn = 0.f;
      if (fabsf(ga) > 1e-7f * sqrtf(alo * ahi) && fabsf(ga) > 1e-35f) {
        const float zeta = (ahi - alo) / (2.f * ga);
        const float t = copysignf(1.f, zeta) / (fabsf(zeta) + sqrtf(1.f + zeta * zeta));
        c = rsqrtf(1.f + t * t); sn = c * t;
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) a[i] = lo ? (c * a[i] - sn * b[i]) : (sn * b[i] + c * a[i]);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float w = __shfl_sync(0xffffffffu, v[i], src);
        v[i] = lo ? (c * v[i] - sn * w) : (sn * w + c * v[i]);
      }
    }
  }
  if (live && j < NV) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) s += a[i] * a[i];
    s = sqrtf(s);
    const float inv = s > 0.f ? 1.f / s : 0.f;
    Sv[(size_t)j * ST + m] = s;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (i < NV) { Uc[(size_t)(i * NV + j) * ST + m] = a[i] * inv; Rm[(size_t)(i * NV + j) * ST + m] = v[i]; }
  }
}
'''


def load_ranks(spec):
    """'path.json#key' -> list (Mamba layer order) of per-head rank lists"""
    path, key = spec.split("#")
    d = json.load(open(os.path.expanduser(path)))[key]
    return [list(map(int, d[k])) for k in sorted(d, key=lambda s: int(s))]


_ZROW = tl.constexpr(int(os.environ.get("MOLT_ZROW", "0")))
_ZTOL = tl.constexpr(float(os.environ.get("MOLT_ZROW_TOL", "1e-7")))
print(
    f"[MOLT-ZROW] vllm_port/hr_vllm.py: {'singular value < ' + str(_ZTOL) + ' x max -> empty row' if _ZROW else 'off'}",
    flush=True,
)
_GDBG = tl.constexpr(
    int(os.environ.get("MOLT_GS2_DBG", "0"))
)  # debug: 1 = always second pass, 2 = compute both and select
_GS2 = tl.constexpr(int(os.environ.get("MOLT_GS2", "0")))
_NOGS = tl.constexpr(int(os.environ.get("MOLT_K3_NOGS", "0")))
assert (
    int(os.environ.get("MOLT_GS2", "0")) != 8 or os.environ.get("MOLT_K3_COEF") == "1"
), "MOLT_GS2=8 needs MOLT_K3_COEF=1"
assert not int(os.environ.get("MOLT_K3_NOGS", "0")) or int(os.environ.get("MOLT_GS2", "0")) in (
    2,
    4,
    5,
    7,
), "MOLT_K3_NOGS=1 needs MOLT_GS2=2/4/5/7"  # 0: one Gram-Schmidt pass, 2: two on the value side, 3: two for masked heads
print(
    f"[MOLT-GS2] vllm_port/hr_vllm.py: Gram-Schmidt {'twice (value side)' if _GS2 == 2 else 'twice (value side, masked heads)' if _GS2 == 3 else 'second pass when needed (DGKS, value side)' if _GS2 == 4 else 'second pass when needed (DGKS, branch)' if _GS2 == 5 else 'second pass when needed (mode 6)' if _GS2 == 6 else 'once, residual passed to K3 (mode 7)' if _GS2 == 7 else 'coefficients passed to K3 (mode 8)' if _GS2 == 8 else 'once'}",
    flush=True,
)


import os as _os_qg
import triton.language as _tl_qg

_QG = _tl_qg.constexpr(
    int(_os_qg.environ.get("HR_QB_GRP", "1") or 1)
)  # QB: the QG heads of one group share a row


@triton.jit
def _hr_readout(
    X,
    sx,
    DT,
    sdt,
    DTB,
    A,
    DSK,
    Bm,
    Cm,
    sbc,
    IDX,
    CACHE,
    SS,
    Y,
    sy,
    W,
    PB,
    QB,
    PCOL0,
    RK,
    OFF,
    RI,
    POS,
    CNT,
    PREF,
    CAPT,
    R0W,
    NR,
    LYR,
    GS,
    RT,
    ND,
    GSM,
    PA,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // H
    h = pid % H
    g = h // HPG
    slot = tl.load(IDX + b).to(tl.int64)
    slot = tl.maximum(slot, 0)
    lh = LYR * H + h
    r = tl.load(RK + lh)
    off = tl.load(OFF + lh).to(tl.int64)
    ri = tl.load(RI + lh)
    rr = tl.arange(0, KP)
    pp = tl.arange(0, PE)
    pm = pp < P
    nn = tl.arange(0, N)
    rm = rr < r
    n = r + 1
    UL = RT * P
    VL = RT * N
    base = slot * SS
    Uf = tl.load(
        CACHE + base + (off + rr[:, None]) * P + pp[None, :], mask=rm[:, None] & pm[None, :], other=0.0
    ).to(tl.float32)
    Vf = tl.load(CACHE + base + UL + (off + rr[:, None]) * N + nn[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    if _S32:
        sg = load_s32(CACHE + base + UL + VL, off + rr, rm)
    else:
        sg = tl.load(CACHE + base + UL + VL + off + rr, mask=rm, other=0.0).to(tl.float32)
    x = tl.load(X + b * sx + h * P + pp, mask=pm, other=0.0).to(tl.float32)
    dtr = tl.load(DT + b * sdt + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    dt = tl.where(dtr > 20.0, dtr, tl.log(1.0 + tl.exp(dtr)))
    d = tl.exp(dt * tl.load(A + h).to(tl.float32))
    p = dt * x
    q = tl.load(Bm + b * sbc + g * N + nn).to(tl.float32)
    c = tl.load(Cm + b * sbc + g * N + nn).to(tl.float32)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc + tl.load(DSK + h).to(tl.float32) * x
    tl.store(Y + b * sy + h * P + pp, y.to(Y.dtype.element_ty), mask=pm)
    pc = PCOL0 + pid
    tl.store(QB + (pc // _QG) * N + nn, q, mask=(nn < N) & ((h % _QG) == 0))
    ap = tl.sum(Uf * p[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    if _GS2 == 0:
        tl.store(PB + pc * P + pp, p, mask=pm)
    elif _GS2 == 2:  # two passes on the value side: pass the residual to K3
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
        ap = ap + ap2
        tl.store(PB + pc * P + pp, rp, mask=pm)
    elif _GS2 == 8:  # pass coefficients: store p first, then the summed Gram-Schmidt coefficients in PA
        tl.store(PB + pc * P + pp, p, mask=pm)
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        if dgk:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            ap = ap + ap2
        tl.store(PA + pc * KP + tl.arange(0, KP), ap)
    elif _GS2 == 7:  # one pass, the residual goes to the buffer and K3 does no Gram-Schmidt
        tl.store(PB + pc * P + pp, rp, mask=pm)
    elif _GS2 == 6:  # DGKS with the K3 pass: store p first; flagged heads get a second and third pass
        tl.store(PB + pc * P + pp, p, mask=pm)
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        if dgk:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            tl.store(PB + pc * P + pp, rp, mask=pm)  # K3 adds one more pass (the third)
            ap3 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap3[:, None] * Uf, axis=0)
            ap = ap + ap2 + ap3
    elif _GS2 == 5:  # DGKS with a branch: only flagged heads compute the second pass
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        if dgk:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            ap = ap + ap2
        tl.store(PB + pc * P + pp, rp, mask=pm)
    elif _GS2 == 4:  # DGKS: one more pass if the residual norm < original norm / sqrt(2)
        dgk = tl.sum(rp * rp, axis=0) < 0.5 * tl.sum(p * p, axis=0)
        ap2 = tl.sum(Uf * rp[None, :], axis=1)
        rp = tl.where(dgk, rp - tl.sum(ap2[:, None] * Uf, axis=0), rp)
        ap = tl.where(dgk, ap + ap2, ap)
        if _NOGS:
            tl.store(PB + pc * P + pp, rp, mask=pm)  # final residual (K3 does no Gram-Schmidt)
        else:
            tl.store(PB + pc * P + pp, tl.where(dgk, rp, p), mask=pm)
    else:  # second pass for masked heads only; the others store p (matches the K3 recomputation)
        if _GDBG == 1:
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            ap = ap + ap2
            tl.store(PB + pc * P + pp, rp, mask=pm)
        elif _GDBG == 2:
            gsf = tl.load(GSM + lh).to(tl.int32)
            ap2 = tl.sum(Uf * rp[None, :], axis=1)
            rp2 = rp - tl.sum(ap2[:, None] * Uf, axis=0)
            rp = tl.where(gsf != 0, rp2, rp)
            ap = tl.where(gsf != 0, ap + ap2, ap)
            tl.store(PB + pc * P + pp, tl.where(gsf != 0, rp, p), mask=pm)
        else:
            gsf = tl.load(GSM + lh).to(tl.int32)
            if gsf != 0:
                ap2 = tl.sum(Uf * rp[None, :], axis=1)
                rp = rp - tl.sum(ap2[:, None] * Uf, axis=0)
                ap = ap + ap2
            tl.store(PB + pc * P + pp, tl.where(gsf != 0, rp, p), mask=pm)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(rr == r, bp, ap)
    bv = tl.where(rr == r, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(rr[:, None] == rr[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    lr = LYR * NR + ri
    col = (
        ND * (tl.load(PREF + lr) - tl.load(PREF + GS * NR + ri)) + b * tl.load(CNT + lr) + tl.load(POS + lh)
    ).to(tl.int64)
    cap = tl.load(CAPT + ri).to(tl.int64)
    r0 = tl.load(R0W + ri)
    wmask = (rr[:, None] < n) & (rr[None, :] < n)
    tl.store(W + r0 + (rr[:, None] * n + rr[None, :]).to(tl.int64) * cap + col, Wt, mask=wmask)


@triton.jit
def _hr_readout_ps(
    X,
    sx,
    DT,
    sdt,
    DTB,
    A,
    DSK,
    Bm,
    Cm,
    sbc,
    IDX,
    CACHE,
    SS,
    Y,
    sy,
    W,
    PB,
    QB,
    PCOL0,
    RK,
    OFF,
    RI,
    POS,
    CNT,
    PREF,
    CAPT,
    R0W,
    NR,
    LYR,
    GS,
    RT,
    ND,
    GSM,
    PA,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    HPG: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // H
    h = pid % H
    g = h // HPG
    slot = tl.load(IDX + b).to(tl.int64)
    slot = tl.maximum(slot, 0)
    lh = LYR * H + h
    r = tl.load(RK + lh)
    off = tl.load(OFF + lh).to(tl.int64)
    ri = tl.load(RI + lh)
    rr = tl.arange(0, KP)
    pp = tl.arange(0, 64)
    pb_ = tl.arange(0, 16)
    nn = tl.arange(0, N)
    rm = rr < r
    n = r + 1
    UL = RT * P
    VL = RT * N
    base = slot * SS
    Uf = tl.load(CACHE + base + (off + rr[:, None]) * P + pp[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    Ub = tl.load(CACHE + base + (off + rr[:, None]) * P + 64 + pb_[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    Vf = tl.load(CACHE + base + UL + (off + rr[:, None]) * N + nn[None, :], mask=rm[:, None], other=0.0).to(
        tl.float32
    )
    if _S32:
        sg = load_s32(CACHE + base + UL + VL, off + rr, rm)
    else:
        sg = tl.load(CACHE + base + UL + VL + off + rr, mask=rm, other=0.0).to(tl.float32)
    x = tl.load(X + b * sx + h * P + pp).to(tl.float32)
    xb = tl.load(X + b * sx + h * P + 64 + pb_).to(tl.float32)
    dtr = tl.load(DT + b * sdt + h).to(tl.float32) + tl.load(DTB + h).to(tl.float32)
    dt = tl.where(dtr > 20.0, dtr, tl.log(1.0 + tl.exp(dtr)))
    d = tl.exp(dt * tl.load(A + h).to(tl.float32))
    p = dt * x
    pb = dt * xb
    q = tl.load(Bm + b * sbc + g * N + nn).to(tl.float32)
    c = tl.load(Cm + b * sbc + g * N + nn).to(tl.float32)
    w = tl.sum(Vf * c[None, :], axis=1) * sg * d
    qc = tl.sum(q * c, axis=0)
    sk = tl.load(DSK + h).to(tl.float32)
    y = tl.sum(w[:, None] * Uf, axis=0) + p * qc + sk * x
    tl.store(Y + b * sy + h * P + pp, y.to(Y.dtype.element_ty))
    yb = tl.sum(w[:, None] * Ub, axis=0) + pb * qc + sk * xb
    tl.store(Y + b * sy + h * P + 64 + pb_, yb.to(Y.dtype.element_ty))
    pc = PCOL0 + pid
    tl.store(QB + (pc // _QG) * N + nn, q, mask=(nn < N) & ((h % _QG) == 0))
    ap = tl.sum(Uf * p[None, :], axis=1) + tl.sum(Ub * pb[None, :], axis=1)
    rp = p - tl.sum(ap[:, None] * Uf, axis=0)
    rpb = pb - tl.sum(ap[:, None] * Ub, axis=0)
    dgk = tl.sum(rp * rp, axis=0) + tl.sum(rpb * rpb, axis=0) < 0.5 * (
        tl.sum(p * p, axis=0) + tl.sum(pb * pb, axis=0)
    )
    ap2 = tl.sum(Uf * rp[None, :], axis=1) + tl.sum(Ub * rpb[None, :], axis=1)
    rp = tl.where(dgk, rp - tl.sum(ap2[:, None] * Uf, axis=0), rp)
    rpb = tl.where(dgk, rpb - tl.sum(ap2[:, None] * Ub, axis=0), rpb)
    ap = tl.where(dgk, ap + ap2, ap)
    tl.store(PB + pc * P + pp, rp)
    tl.store(PB + pc * P + 64 + pb_, rpb)
    bp = tl.sqrt(tl.sum(rp * rp, axis=0) + tl.sum(rpb * rpb, axis=0))
    bp = tl.where(bp > 1e-30, bp, 0.0)
    aq = tl.sum(Vf * q[None, :], axis=1)
    rq = q - tl.sum(aq[:, None] * Vf, axis=0)
    bq = tl.sqrt(tl.sum(rq * rq, axis=0))
    bq = tl.where(bq > 1e-30, bq, 0.0)
    av = tl.where(rr == r, bp, ap)
    bv = tl.where(rr == r, bq, aq)
    dg = tl.where(rm, d * sg, 0.0)
    Wt = tl.where(rr[:, None] == rr[None, :], dg[:, None], 0.0) + av[:, None] * bv[None, :]
    lr = LYR * NR + ri
    col = (
        ND * (tl.load(PREF + lr) - tl.load(PREF + GS * NR + ri)) + b * tl.load(CNT + lr) + tl.load(POS + lh)
    ).to(tl.int64)
    cap = tl.load(CAPT + ri).to(tl.int64)
    r0 = tl.load(R0W + ri)
    wmask = (rr[:, None] < n) & (rr[None, :] < n)
    tl.store(W + r0 + (rr[:, None] * n + rr[None, :]).to(tl.int64) * cap + col, Wt, mask=wmask)


@triton.jit
def _hr_k3(
    CACHE,
    SS,
    IDX,
    PB,
    QB,
    Uc,
    Rm,
    Sin,
    PCOL0,
    RK,
    OFF,
    RI,
    POS,
    CNT,
    PREF,
    CAPT,
    R0W,
    R0S,
    NR,
    LYR,
    GS,
    RT,
    ND,
    H: tl.constexpr,
    P: tl.constexpr,
    PE: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // H
    h = pid % H
    slot = tl.load(IDX + b).to(tl.int64)
    valid = slot >= 0
    slot = tl.maximum(slot, 0)
    lh = LYR * H + h
    r = tl.load(RK + lh)
    off = tl.load(OFF + lh).to(tl.int64)
    ri = tl.load(RI + lh)
    n = r + 1
    lr = LYR * NR + ri
    col = (
        ND * (tl.load(PREF + lr) - tl.load(PREF + GS * NR + ri)) + b * tl.load(CNT + lr) + tl.load(POS + lh)
    ).to(tl.int64)
    cap = tl.load(CAPT + ri).to(tl.int64)
    r0 = tl.load(R0W + ri)
    r0s = tl.load(R0S + ri)
    UL = RT * P
    VL = RT * N
    U = CACHE + slot * SS + off * P
    V = CACHE + slot * SS + UL + off * N
    S = CACHE + slot * SS + UL + VL + off
    c = tl.arange(0, KP)
    pp = tl.arange(0, PE)
    pm = pp < P
    nn = tl.arange(0, N)
    cm = c < n
    sv = tl.load(Sin + r0s + c.to(tl.int64) * cap + col, mask=cm, other=3.0e38)
    mn = tl.min(sv, axis=0)
    m = tl.min(tl.where(sv == mn, c, 1000), axis=0)
    keep = cm & (c != m) & valid
    dst = c - (c > m).to(tl.int32)
    pc = PCOL0 + pid
    p = tl.load(PB + pc * P + pp, mask=pm, other=0.0).to(tl.float32)
    rp = p
    accu = tl.zeros([KP, PE], tl.float32)
    for k in range(0, r):
        ok = k < r
        Ur = tl.load(U + k * P + pp, mask=ok & (pp < P), other=0.0).to(tl.float32)
        ap = tl.sum(Ur * p, axis=0)
        rp = rp - ap * Ur
        ucol = tl.load(Uc + r0 + (k * n + c).to(tl.int64) * cap + col, mask=cm & ok, other=0.0)
        accu += ucol[:, None] * Ur[None, :]
    bp2 = tl.sqrt(tl.sum(rp * rp, axis=0))
    ep = rp * tl.where(bp2 > 1e-30, 1.0 / tl.maximum(bp2, 1e-30), 0.0)
    ucol = tl.load(Uc + r0 + (r * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
    accu += ucol[:, None] * ep[None, :]
    nu = tl.sqrt(tl.sum(accu * accu, axis=1))
    iu = tl.where(nu > 0, 1.0 / tl.where(nu > 0, nu, 1.0), 0.0)
    if _ZROW:
        smax = tl.max(tl.where(cm, sv, 0.0), axis=0)
        live = sv > _ZTOL * smax
        iu = tl.where(live, iu, 0.0)
    tl.store(
        U + dst[:, None] * P + pp[None, :],
        (accu * iu[:, None]).to(U.dtype.element_ty),
        mask=keep[:, None] & (pp[None, :] < P),
    )
    q = tl.load(QB + (pc // _QG) * N + nn).to(tl.float32)
    rq = q
    accv = tl.zeros([KP, N], tl.float32)
    for k in range(0, r):
        ok = k < r
        Vr = tl.load(V + k * N + nn, mask=ok & (nn < N), other=0.0).to(tl.float32)
        aq = tl.sum(Vr * q, axis=0)
        rq = rq - aq * Vr
        rcol = tl.load(Rm + r0 + (k * n + c).to(tl.int64) * cap + col, mask=cm & ok, other=0.0)
        accv += rcol[:, None] * Vr[None, :]
    bq2 = tl.sqrt(tl.sum(rq * rq, axis=0))
    eq = rq * tl.where(bq2 > 1e-30, 1.0 / tl.maximum(bq2, 1e-30), 0.0)
    rcol = tl.load(Rm + r0 + (r * n + c).to(tl.int64) * cap + col, mask=cm, other=0.0)
    accv += rcol[:, None] * eq[None, :]
    nv = tl.sqrt(tl.sum(accv * accv, axis=1))
    iv = tl.where(nv > 0, 1.0 / tl.where(nv > 0, nv, 1.0), 0.0)
    tl.store(
        V + dst[:, None] * N + nn[None, :],
        (accv * iv[:, None]).to(V.dtype.element_ty),
        mask=keep[:, None] & (nn[None, :] < N),
    )
    sst = sv * nu * nv
    if _ZROW:
        sst = tl.where(live, sst, 0.0)
    tl.store(S + dst, (sst).to(S.dtype.element_ty), mask=keep)
