"""Jacobi SVD and rotation in one CUDA kernel per rank class."""

import os
import numpy as np
import cupy as cp
import torch
from hr_vllm import _cp_stream

K23 = os.environ.get("HR_K23", "0") == "1"
CHECK = os.environ.get("HR_K23_CHECK", "0") == "1"  # debug: compare with separate K2 and K3
CHECK_N = int(os.environ.get("HR_K23_CHECK_N", "12"))
_REG, _NCHK = {}, [0]
MAXG = 6  # max layers per group (MOLT_GROUP <= 6)

K23_SRC = r'''
#include <cuda_fp16.h>
__constant__ int PART[1024];

#define LARGS unsigned long long c0, unsigned long long c1, unsigned long long c2, unsigned long long c3,       \
  unsigned long long c4, unsigned long long c5, unsigned long long i0, unsigned long long i1,                 \
  unsigned long long i2, unsigned long long i3, unsigned long long i4, unsigned long long i5, long long s0, long long s1, long long s2, long long s3,        \
  long long s4, long long s5, int r0, int r1, int r2, int r3, int r4, int r5,                                 \
  int h0, int h1, int h2, int h3, int h4, int h5, int f0, int f1, int f2, int f3, int f4, int f5, int f6
#define LUNPACK                                                                                                \
  const unsigned long long cc[6] = {c0, c1, c2, c3, c4, c5};                                                  \
  const unsigned long long ii[6] = {i0, i1, i2, i3, i4, i5};   /* per-layer slot index (vLLM: differs by layer) */ \
  const long long ss[6] = {s0, s1, s2, s3, s4, s5};                                                           \
  const int rt[6] = {r0, r1, r2, r3, r4, r5};                                                                 \
  const int hb[6] = {h0, h1, h2, h3, h4, h5};                                                                 \
  const int pf[7] = {f0, f1, f2, f3, f4, f5, f6};

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// column m of this rank class in the group -> factor pointers in the layer's cache, PB/QB column, validity
template<typename IT>
__device__ __forceinline__ bool colmap(const int m, const int nd, const int H, const int P, const int N,
    const int Gg, const int gs, const unsigned long long* cc, const long long* ss, const int* rt,
    const int* hb, const int* pf, const int* __restrict__ HL, const int* __restrict__ OFF,
    const unsigned long long* ii, __half*& U, __half*& V, __half*& S, long long& pc) {
  int jl = 0;
  while (jl < Gg - 1 && m >= nd * (pf[jl + 1] - pf[0])) ++jl;
  const int q = m - nd * (pf[jl] - pf[0]);
  const int cn = pf[jl + 1] - pf[jl];
  const int b = q / cn, jj = q - b * cn;
  const long long o = gs + jl;
  const long long h = HL[hb[jl] + jj];
  const long long off = OFF[o * H + h];
  long long slot = (long long)reinterpret_cast<const IT*>(ii[jl])[b];
  const bool valid = slot >= 0;
  if (slot < 0) slot = 0;
  __half* base = reinterpret_cast<__half*>(cc[jl]) + slot * ss[jl];
  const long long RT = rt[jl];
  U = base + off * P;
  V = base + RT * P + off * N;
  S = base + RT * P + RT * N + off;
  pc = (long long)jl * nd * H + (long long)b * H + h;
  return valid;
}

// K3 for one column (one warp), rank NR = R+1 is a compile-time constant (as _hr_k3c).
//   lane layout: U row element pp = 64*ch + 2*lane + e (ch, e in {0,1}; P even, P <= 128),
//                V row element nn = 4*lane + e (N == 128).  VEC: half2 / 8-byte loads+stores (needs aligned rows);
//   the arithmetic is identical with VEC on/off. All multiply-adds are explicit fmaf (module built with --fmad=false)
//   so the compiler cannot contract differently in the fused and split kernels -> bit-identical results.
template<bool VEC>
__device__ __forceinline__ void ld_u(const __half* row, const int lane, const int P, float* x) {
#pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    const int pp = 64 * ch + 2 * lane;
    if (pp < P) {
      if (VEC) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(row + pp)); x[2 * ch] = f.x; x[2 * ch + 1] = f.y; }
      else { x[2 * ch] = __half2float(row[pp]); x[2 * ch + 1] = __half2float(row[pp + 1]); }
    } else { x[2 * ch] = 0.f; x[2 * ch + 1] = 0.f; }
  }
}
template<bool VEC>
__device__ __forceinline__ void st_u(__half* row, const int lane, const int P, const float* x, const float sc) {
#pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    const int pp = 64 * ch + 2 * lane;
    if (pp < P) {
      const float a0 = x[2 * ch] * sc, a1 = x[2 * ch + 1] * sc;
      if (VEC) *reinterpret_cast<__half2*>(row + pp) = __floats2half2_rn(a0, a1);
      else { row[pp] = __float2half_rn(a0); row[pp + 1] = __float2half_rn(a1); }
    }
  }
}
template<bool VEC>
__device__ __forceinline__ void ld_v(const __half* row, const int lane, float* x) {
  const int nn = 4 * lane;
  if (VEC) {
    const uint2 raw = *reinterpret_cast<const uint2*>(row + nn);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
  } else {
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] = __half2float(row[nn + e]);
  }
}
template<bool VEC>
__device__ __forceinline__ void st_v(__half* row, const int lane, const float* x, const float sc) {
  const int nn = 4 * lane;
  const float a0 = x[0] * sc, a1 = x[1] * sc, a2 = x[2] * sc, a3 = x[3] * sc;
  if (VEC) {
    uint2 raw;
    *reinterpret_cast<__half2*>(&raw.x) = __floats2half2_rn(a0, a1);
    *reinterpret_cast<__half2*>(&raw.y) = __floats2half2_rn(a2, a3);
    *reinterpret_cast<uint2*>(row + nn) = raw;
  } else {
    row[nn] = __float2half_rn(a0); row[nn + 1] = __float2half_rn(a1);
    row[nn + 2] = __float2half_rn(a2); row[nn + 3] = __float2half_rn(a3);
  }
}

template<int NR, bool VEC>
__device__ __forceinline__ void k3col(const float* Uc, const float* Rm, const float* Sv, const long long es,
    __half* U, __half* V, __half* S, const long long pc, const bool valid,
    const float* __restrict__ PB, const float* __restrict__ QB, const int P) {
  constexpr int R = NR - 1;
  constexpr int N = 128;
  const int lane = threadIdx.x & 31;
  float sv[NR], nu[NR], nv[NR];
  float mn = 3.0e38f;
#pragma unroll
  for (int c = 0; c < NR; ++c) { sv[c] = Sv[c * es]; mn = fminf(mn, sv[c]); }
  int ms = 1000;
#pragma unroll
  for (int c = NR - 1; c >= 0; --c) if (sv[c] == mn) ms = c;
  {  // ---- U ----
    float p[4], rp[4], acc[NR][4];
#pragma unroll
    for (int ch = 0; ch < 2; ++ch)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int pp = 64 * ch + 2 * lane + e;
        p[2 * ch + e] = pp < P ? PB[pc * P + pp] : 0.f;
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      rp[i] = p[i];
#pragma unroll
      for (int c = 0; c < NR; ++c) acc[c][i] = 0.f;
    }
#pragma unroll
    for (int k = 0; k < R; ++k) {
      float ur[4];
      ld_u<VEC>(U + k * P, lane, P, ur);
      float t = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) t = fmaf(ur[i], p[i], t);
      const float ap = wsum(t);
#pragma unroll
      for (int i = 0; i < 4; ++i) rp[i] = fmaf(-ap, ur[i], rp[i]);
#pragma unroll
      for (int c = 0; c < NR; ++c) {
        const float u = Uc[(k * NR + c) * es];
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[c][i] = fmaf(u, ur[i], acc[c][i]);
      }
    }
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) t = fmaf(rp[i], rp[i], t);
    const float bp2 = sqrtf(wsum(t));
    const float sc = bp2 > 1e-30f ? 1.f / fmaxf(bp2, 1e-30f) : 0.f;
#pragma unroll
    for (int c = 0; c < NR; ++c) {
      const float u = Uc[(R * NR + c) * es];
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[c][i] = fmaf(u, rp[i] * sc, acc[c][i]);
    }
#pragma unroll
    for (int c = 0; c < NR; ++c) {
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) s2 = fmaf(acc[c][i], acc[c][i], s2);
      nu[c] = sqrtf(wsum(s2));
    }
    __syncwarp();
    if (valid) {
#pragma unroll
      for (int c = 0; c < NR; ++c)
        if (c != ms) st_u<VEC>(U + (c - (c > ms ? 1 : 0)) * P, lane, P, acc[c], nu[c] > 0.f ? 1.f / nu[c] : 0.f);
    }
  }
  {  // ---- V ----
    float q[4], rq[4], acc[NR][4];
    {
      const float4 f = *reinterpret_cast<const float4*>(QB + pc * N + 4 * lane);
      q[0] = f.x; q[1] = f.y; q[2] = f.z; q[3] = f.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      rq[i] = q[i];
#pragma unroll
      for (int c = 0; c < NR; ++c) acc[c][i] = 0.f;
    }
#pragma unroll
    for (int k = 0; k < R; ++k) {
      float vr[4];
      ld_v<VEC>(V + k * N, lane, vr);
      float t = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) t = fmaf(vr[i], q[i], t);
      const float aq = wsum(t);
#pragma unroll
      for (int i = 0; i < 4; ++i) rq[i] = fmaf(-aq, vr[i], rq[i]);
#pragma unroll
      for (int c = 0; c < NR; ++c) {
        const float r = Rm[(k * NR + c) * es];
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[c][i] = fmaf(r, vr[i], acc[c][i]);
      }
    }
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) t = fmaf(rq[i], rq[i], t);
    const float bq2 = sqrtf(wsum(t));
    const float sc = bq2 > 1e-30f ? 1.f / fmaxf(bq2, 1e-30f) : 0.f;
#pragma unroll
    for (int c = 0; c < NR; ++c) {
      const float r = Rm[(R * NR + c) * es];
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[c][i] = fmaf(r, rq[i] * sc, acc[c][i]);
    }
#pragma unroll
    for (int c = 0; c < NR; ++c) {
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) s2 = fmaf(acc[c][i], acc[c][i], s2);
      nv[c] = sqrtf(wsum(s2));
    }
    __syncwarp();
    if (valid) {
#pragma unroll
      for (int c = 0; c < NR; ++c)
        if (c != ms) st_v<VEC>(V + (c - (c > ms ? 1 : 0)) * N, lane, acc[c], nv[c] > 0.f ? 1.f / nv[c] : 0.f);
    }
  }
  if (valid && lane == 0) {
#pragma unroll
    for (int c = 0; c < NR; ++c)
      if (c != ms) S[c - (c > ms ? 1 : 0)] = __float2half_rn(sv[c] * nu[c] * nv[c]);
  }
}

// ---- Jacobi (one thread per matrix, as hr_jac): writes me = [A_normalized (n*n) | Q (n*n) | s (n)] ----
template<int NN, int SW>
__device__ __forceinline__ void jac_t(const float* __restrict__ W, const int capw, const int m, float* me,
                                      const long long es) {
  float A[NN * NN], Q[NN * NN];
#pragma unroll
  for (int i = 0; i < NN; ++i)
#pragma unroll
    for (int j = 0; j < NN; ++j) { A[i * NN + j] = W[(size_t)(i * NN + j) * capw + m]; Q[i * NN + j] = (i == j) ? 1.f : 0.f; }
#pragma unroll 1
  for (int s = 0; s < SW; ++s) {
#pragma unroll
    for (int p = 0; p < NN - 1; ++p) {
#pragma unroll
      for (int q = p + 1; q < NN; ++q) {
        float al = 0.f, be = 0.f, ga = 0.f;
#pragma unroll
        for (int i = 0; i < NN; ++i) { const float a = A[i * NN + p], b = A[i * NN + q]; al = fmaf(a, a, al); be = fmaf(b, b, be); ga = fmaf(a, b, ga); }
        if (fabsf(ga) > 1e-7f * sqrtf(al * be) && fabsf(ga) > 1e-35f) {
          const float zeta = (be - al) / (2.f * ga);
          const float t = copysignf(1.f, zeta) / (fabsf(zeta) + sqrtf(1.f + zeta * zeta));
          const float c = rsqrtf(1.f + t * t), sn = c * t;
#pragma unroll
          for (int i = 0; i < NN; ++i) { const float a = A[i * NN + p], b = A[i * NN + q]; A[i * NN + p] = fmaf(c, a, -(sn * b)); A[i * NN + q] = fmaf(sn, a, c * b); }
#pragma unroll
          for (int i = 0; i < NN; ++i) { const float a = Q[i * NN + p], b = Q[i * NN + q]; Q[i * NN + p] = fmaf(c, a, -(sn * b)); Q[i * NN + q] = fmaf(sn, a, c * b); }
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < NN; ++j) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NN; ++i) s = fmaf(A[i * NN + j], A[i * NN + j], s);
    s = sqrtf(s);
    const float inv = s > 0.f ? 1.f / s : 0.f;
    me[(2 * NN * NN + j) * es] = s;
#pragma unroll
    for (int i = 0; i < NN; ++i) { me[(i * NN + j) * es] = A[i * NN + j] * inv; me[(NN * NN + i * NN + j) * es] = Q[i * NN + j]; }
  }
}

// ---- Jacobi (lane-parallel, MPW = 32/S matrices per warp, round-robin pairs as hr_jac16w); whole warp calls.
//      matrix m0+g is written to base + g*STR ----
template<int S, int SW>
__device__ __forceinline__ void jac_p(const float* __restrict__ W, const int capw, const int n, const int poff,
                                      const int m0, const int Mi, float* base, const long long mstride,
                                      const long long es) {
  constexpr int MPW = 32 / S;
  const int STR = 2 * S * S + S;
  const int lane = threadIdx.x & 31;
  const int g = lane / S, j = lane - g * S;
  const bool act = g < MPW;
  const bool live = act && (m0 + g) < Mi;
  float a[S], v[S], b[S];
#pragma unroll
  for (int i = 0; i < S; ++i) {
    a[i] = (live && i < n && j < n) ? W[(size_t)(i * n + j) * capw + m0 + g] : 0.f;
    v[i] = (act && i == j) ? 1.f : 0.f;
  }
#pragma unroll 1
  for (int s = 0; s < SW; ++s) {
#pragma unroll 1
    for (int r = 0; r < S - 1; ++r) {
      const int pq = act ? PART[poff + r * S + j] : 0;
      const int src = act ? g * S + pq : lane;
      float al = 0.f, be = 0.f, ga = 0.f;
#pragma unroll
      for (int i = 0; i < S; ++i) {
        b[i] = __shfl_sync(0xffffffffu, a[i], src);
        al = fmaf(a[i], a[i], al); be = fmaf(b[i], b[i], be); ga = fmaf(a[i], b[i], ga);
      }
      const bool lo = j < pq;
      const float alo = lo ? al : be, ahi = lo ? be : al;
      float c = 1.f, sn = 0.f;
      if (act && fabsf(ga) > 1e-7f * sqrtf(alo * ahi) && fabsf(ga) > 1e-35f) {
        const float zeta = (ahi - alo) / (2.f * ga);
        const float t = copysignf(1.f, zeta) / (fabsf(zeta) + sqrtf(1.f + zeta * zeta));
        c = rsqrtf(1.f + t * t); sn = c * t;
      }
#pragma unroll
      for (int i = 0; i < S; ++i) a[i] = lo ? fmaf(c, a[i], -(sn * b[i])) : fmaf(sn, b[i], c * a[i]);
#pragma unroll
      for (int i = 0; i < S; ++i) {
        const float x = __shfl_sync(0xffffffffu, v[i], src);
        v[i] = lo ? fmaf(c, v[i], -(sn * x)) : fmaf(sn, x, c * v[i]);
      }
    }
  }
  if (live && j < n) {
    float* me = base + g * mstride;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < S; ++i) s = fmaf(a[i], a[i], s);
    s = sqrtf(s);
    const float inv = s > 0.f ? 1.f / s : 0.f;
    me[(2 * n * n + j) * es] = s;
#pragma unroll
    for (int i = 0; i < S; ++i)
      if (i < n) { me[(i * n + j) * es] = a[i] * inv; me[(n * n + i * n + j) * es] = v[i]; }
  }
}

// (a) FUSED small cores (small batch): warp 0 runs jac_t for 32 matrices into shared, then 8 warps rotate 4 each
template<int NN, int SW, typename IT, bool VEC>
__global__ void hr_k23t(const float* __restrict__ W, const int capw, const float* __restrict__ PB,
                        const float* __restrict__ QB, const IT* __restrict__ IDX, const int* __restrict__ HL,
                        const int* __restrict__ OFF, const int H, const int P, const int N, const int nd,
                        const int Mi, const int Gg, const int gs, LARGS) {
  LUNPACK
  extern __shared__ float sm[];
  const int STR = 2 * NN * NN + NN;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
  const int m0 = blockIdx.x * 32;
  if (w == 0 && m0 + lane < Mi) jac_t<NN, SW>(W, capw, m0 + lane, sm + lane * STR, 1);
  __syncthreads();
  const int per = 32 / nw;
  for (int t = w * per; t < w * per + per; ++t) {
    const int mc = m0 + t;
    if (mc >= Mi) break;
    __half *U, *V, *Sx; long long pc;
    const bool valid = colmap<IT>(mc, nd, H, P, N, Gg, gs, cc, ss, rt, hb, pf, HL, OFF, ii, U, V, Sx, pc);
    const float* me = sm + t * STR;
    k3col<NN, VEC>(me, me + NN * NN, me + 2 * NN * NN, 1, U, V, Sx, pc, valid, PB, QB, P);
  }
}

// (b) FUSED large cores (small batch): warp 0 runs jac_p, then warp w rotates matrix w
template<int S, int SW, typename IT, int NR, bool VEC>
__global__ void hr_k23p(const float* __restrict__ W, const int capw, const float* __restrict__ PB,
                        const float* __restrict__ QB, const IT* __restrict__ IDX, const int* __restrict__ HL,
                        const int* __restrict__ OFF, const int H, const int P, const int N, const int nd,
                        const int Mi, const int Gg, const int gs, const int n, const int poff, LARGS) {
  LUNPACK
  constexpr int MPW = 32 / S;
  extern __shared__ float sm[];
  const int STR = 2 * S * S + S;
  const int w = threadIdx.x >> 5;
  const int m0 = blockIdx.x * MPW;
  if (w == 0) jac_p<S, SW>(W, capw, NR, poff, m0, Mi, sm, STR, 1);
  __syncthreads();
  const int mc = m0 + w;
  if (w < MPW && mc < Mi) {
    __half *U, *V, *Sx; long long pc;
    const bool valid = colmap<IT>(mc, nd, H, P, N, Gg, gs, cc, ss, rt, hb, pf, HL, OFF, ii, U, V, Sx, pc);
    const float* me = sm + w * STR;
    k3col<NR, VEC>(me, me + NR * NR, me + 2 * NR * NR, 1, U, V, Sx, pc, valid, PB, QB, P);
  }
}

// ---- SPLIT path (large batch): the SAME device functions, every thread busy; Jacobi results go through a
//      scratch buffer G (matrix m at G + m*STR, exact fp32) -> bit-identical to the fused kernels ----
template<int NN, int SW>
__global__ void hr_j23t(const float* __restrict__ W, const int capw, const int Mi, float* __restrict__ G,
                        const int capg) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < Mi) jac_t<NN, SW>(W, capw, m, G + m, capg);
}

template<int S, int SW>
__global__ void hr_j23p(const float* __restrict__ W, const int capw, const int Mi, const int n, const int poff,
                        float* __restrict__ G, const int capg) {
  constexpr int MPW = 32 / S;
  const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int m0 = wg * MPW;
  if (m0 < Mi) jac_p<S, SW>(W, capw, n, poff, m0, Mi, G + m0, 1, capg);
}

template<int NR, typename IT, bool VEC>
__global__ void hr_k3g(const float* __restrict__ G, const int capg, const int n, const float* __restrict__ PB,
                       const float* __restrict__ QB, const int* __restrict__ HL, const int* __restrict__ OFF,
                       const int H, const int P, const int N, const int nd, const int Mi, const int Gg, const int gs,
                       LARGS) {
  LUNPACK
  const int mc = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (mc >= Mi) return;                                            // whole warp leaves together
  __half *U, *V, *Sx; long long pc;
  const bool valid = colmap<IT>(mc, nd, H, P, N, Gg, gs, cc, ss, rt, hb, pf, HL, OFF, ii, U, V, Sx, pc);
  const float* me = G + mc;
  const long long es = capg;
  k3col<NR, VEC>(me, me + NR * NR * es, me + 2 * NR * NR * es, es, U, V, Sx, pc, valid, PB, QB, P);
}
'''

ITS = ("int", "long long")
TWARPS = 8  # (a) warps per block (each rotates 32/TWARPS matrices)
TMAXN = int(os.environ.get("HR_K23_TMAXN", "5"))
MAXB = int(
    os.environ.get("HR_K23_MAXB", "32")
)  # auto: nd <= MAXB fused K23, larger -> original Jacobi + Triton K3c
MODE = os.environ.get("HR_K23_MODE", "auto")  # auto, fused or split


def _even(n):
    return n + (n & 1)


def _part(S):
    """Round-robin pairs for S columns (S even)"""
    part = []
    for rd in range(S - 1):
        arr = [0] + [1 + (k + rd) % (S - 1) for k in range(S - 1)]
        pr = [0] * S
        for i in range(S // 2):
            pr[arr[i]], pr[arr[S - 1 - i]] = arr[S - 1 - i], arr[i]
        part += pr
    return part


def _init_k23_full(dec, sweeps=6):
    """Compiles the kernels for the rank classes of this decoder"""
    dec.k23_kind = ["t" if n <= TMAXN else "p" for n in dec.nsz]
    assert dec.N == 128 and dec.P % 2 == 0 and dec.P <= 128, (
        "K23 v8 layout needs N == 128, even P <= 128",
        dec.P,
        dec.N,
    )
    names = []
    for n, k in zip(dec.nsz, dec.k23_kind):
        if k == "t":
            names.append(f"hr_j23t<{n},{sweeps}>")
        else:
            names.append(f"hr_j23p<{_even(n)},{sweeps}>")
        for it in ITS:
            for v in ("true", "false"):
                names.append(
                    f"hr_k23t<{n},{sweeps},{it},{v}>"
                    if k == "t"
                    else f"hr_k23p<{_even(n)},{sweeps},{it},{n},{v}>"
                )
                names.append(f"hr_k3g<{n},{it},{v}>")
    names = sorted(set(names))
    mod = cp.RawModule(code=K23_SRC, options=("-std=c++14", "--fmad=false"), name_expressions=names)
    table, poff = [], {}
    for S in sorted({_even(n) for n, k in zip(dec.nsz, dec.k23_kind) if k == "p"}):
        poff[S] = len(table)
        table += _part(S)
    assert len(table) <= 1024
    if table:
        cp.ndarray((len(table),), cp.int32, mod.get_global("PART"))[...] = cp.asarray(table, dtype=cp.int32)
    dec.k23_mod, dec.k23_sw, dec.k23_poff = mod, sweeps, poff
    dec.k23_fns = {nm: mod.get_function(nm) for nm in names}
    dec.k23_HL, dec.k23_OFF = cp.asarray(dec.HL), cp.asarray(dec.t.OFF)
    dec.k23_str = [
        2 * n * n + n if k == "t" else 2 * _even(n) ** 2 + _even(n) for n, k in zip(dec.nsz, dec.k23_kind)
    ]
    dec.k23_G = None  # split-path scratch, allocated on first use
    dec.k23_mode = MODE
    dec.k23_vec = None  # None: auto (aligned rows), True/False: force (tests)
    dec.k23 = True
    if CHECK and not getattr(dec.__class__, "_k23_wrapped", False):
        orig = dec.__class__.layer

        def layer(self, o, cache16, *a, **k):
            _REG[o] = cache16
            return orig(self, o, cache16, *a, **k)

        dec.__class__.layer = layer
        dec.__class__._k23_wrapped = True
    print(
        f"[HR-K23] Jacobi+K3 v10 (fused nd<={MAXB}, original path above; mode {MODE}; vec K3, exact fma) | classes {dec.t.classes} kind {dec.k23_kind} | regs "
        f"{ {nm: f.num_regs for nm, f in dec.k23_fns.items() if 'long' not in nm and 'false' not in nm} } | spill "
        f"{ {nm: f.local_size_bytes for nm, f in dec.k23_fns.items() if 'long' not in nm and 'false' not in nm} }",
        flush=True,
    )


def launch_k23(dec, buf, nd, M, gs, ge):
    """Jacobi and rotation of one group, one launch per rank class"""
    if dec.k23_mode == "auto" and nd > MAXB:
        return False  # large batch: original path (faster there)
    split = dec.k23_mode == "split"
    if split and dec.k23_G is None:  # Jacobi results (fp32), matrix m at m*STR
        dec.k23_G = [
            torch.empty(dec.cap[i] * dec.k23_str[i] + 64, dtype=torch.float32, device="cuda")
            for i in range(len(dec.nsz))
        ]
        print(f"[HR-K23] split scratch {sum(g.numel() for g in dec.k23_G) * 4 / 2**20:.1f} MiB", flush=True)
    t = dec.t
    pend = buf["pending"]
    Gg = ge - gs
    assert len(pend) == Gg <= MAXG, (len(pend), Gg)
    for jl, (_, _, j, o) in enumerate(pend):
        assert j == jl and o == gs + jl, (j, jl, o, gs)
    idx = pend[0][1]
    it = "int" if idx.dtype == torch.int32 else "long long"
    for p in pend:  # each layer has its OWN slot index in vLLM (hybrid KV groups)
        assert p[1].dtype == idx.dtype and p[1].is_contiguous() and p[1].numel() >= nd, (
            p[1].dtype,
            p[1].shape,
        )
    pad = MAXG - Gg
    cps = [np.uint64(p[0].data_ptr()) for p in pend] + [np.uint64(0)] * pad
    ips = [np.uint64(p[1].data_ptr()) for p in pend] + [np.uint64(0)] * pad
    sss = [np.int64(p[0].stride(0)) for p in pend] + [np.int64(0)] * pad
    rts = [np.int32(t.RT[p[3]]) for p in pend] + [np.int32(0)] * pad
    PBc, QBc, IDX = cp.asarray(buf["PB"]), cp.asarray(buf["QB"]), cp.asarray(idx)
    if dec.k23_vec is None:  # 8-byte aligned V rows / 4-byte U rows
        vec = all(
            p[0].data_ptr() % 8 == 0 and p[0].stride(0) % 4 == 0 and (t.RT[p[3]] * dec.P) % 4 == 0
            for p in pend
        )
    else:
        vec = dec.k23_vec
    vs = "true" if vec else "false"
    assert buf["QB"].data_ptr() % 16 == 0
    head = (np.int32(dec.H), np.int32(dec.P), np.int32(dec.N), np.int32(nd))

    def _go():
        with _cp_stream():
            for i, n in enumerate(dec.nsz):
                Mi = nd * (t.pref[ge][i] - t.pref[gs][i])
                if Mi <= 0:
                    continue
                hbs = [np.int32(dec.hloff[gs + jl][i]) for jl in range(Gg)] + [np.int32(0)] * pad
                pfs = [np.int32(t.pref[gs + jl][i]) for jl in range(Gg + 1)] + [np.int32(t.pref[ge][i])] * pad
                tail = tuple(cps + ips + sss + rts + hbs + pfs)
                base = (
                    (buf["views"][i][0], np.int32(dec.cap[i]), PBc, QBc, IDX, dec.k23_HL, dec.k23_OFF)
                    + head
                    + (np.int32(Mi), np.int32(Gg), np.int32(gs))
                )
                if split:
                    Gc = cp.asarray(dec.k23_G[i])
                    if dec.k23_kind[i] == "t":
                        dec.k23_fns[f"hr_j23t<{n},{dec.k23_sw}>"](
                            ((Mi + 127) // 128,),
                            (128,),
                            (
                                buf["views"][i][0],
                                np.int32(dec.cap[i]),
                                np.int32(Mi),
                                Gc,
                                np.int32(dec.cap[i]),
                            ),
                        )
                        nm = n
                    else:
                        S = _even(n)
                        mpw = 32 // S
                        wpb = 4
                        dec.k23_fns[f"hr_j23p<{S},{dec.k23_sw}>"](
                            ((Mi + wpb * mpw - 1) // (wpb * mpw),),
                            (32 * wpb,),
                            (
                                buf["views"][i][0],
                                np.int32(dec.cap[i]),
                                np.int32(Mi),
                                np.int32(n),
                                np.int32(dec.k23_poff[S]),
                                Gc,
                                np.int32(dec.cap[i]),
                            ),
                        )
                        nm = S
                    dec.k23_fns[f"hr_k3g<{n},{it},{vs}>"](
                        ((Mi + 7) // 8,),
                        (256,),
                        (Gc, np.int32(dec.cap[i]), np.int32(n), PBc, QBc, dec.k23_HL, dec.k23_OFF)
                        + head
                        + (np.int32(Mi), np.int32(Gg), np.int32(gs))
                        + tail,
                    )
                elif dec.k23_kind[i] == "t":
                    fn = dec.k23_fns[f"hr_k23t<{n},{dec.k23_sw},{it},{vs}>"]
                    fn(((Mi + 31) // 32,), (32 * TWARPS,), base + tail, shared_mem=32 * (2 * n * n + n) * 4)
                else:
                    S = _even(n)
                    mpw = 32 // S
                    fn = dec.k23_fns[f"hr_k23p<{S},{dec.k23_sw},{it},{n},{vs}>"]
                    fn(
                        ((Mi + mpw - 1) // mpw,),
                        (32 * mpw,),
                        base + (np.int32(n), np.int32(dec.k23_poff[S])) + tail,
                        shared_mem=mpw * (2 * S * S + S) * 4,
                    )

    if not (CHECK and _NCHK[0] < CHECK_N):
        _go()
        return True
    _check(dec, buf, nd, M, gs, ge, pend, idx, _go)
    return True


def _probe(c, o, dec, Z):
    t = dec.t
    P, N, H, RT = dec.P, dec.N, dec.H, t.RT[o]
    c = c.reshape(c.shape[0], -1).float()  # one row per slot (cache may be 4-D)
    U = c[:, : RT * P].reshape(-1, RT, P)
    V = c[:, RT * P : RT * (P + N)].reshape(-1, RT, N)
    Sv = c[:, RT * (P + N) : RT * (P + N + 1)]
    coef = Sv[:, :, None] * (V @ Z)
    y = torch.zeros(c.shape[0], H, P, Z.shape[1], device=c.device)
    y.index_add_(1, t.pack[o]["rows_h"], U[:, :, :, None] * coef[:, :, None, :])
    return y


_CH = 1 << 16  # checksum granularity (bytes)


def _csum(st):
    """Checksums of a storage (debugging)"""
    n = st.nbytes() // 4
    t = torch.empty(0, dtype=torch.int32, device=st.device)
    t.set_(st, 0, (n,), (1,))
    w = _CH // 4
    k = n // w
    step = 4096  # 4096 x 64KB = 256MB per slice
    parts = [t[a * w : min(a + step, k) * w].view(-1, w).to(torch.int64).sum(1) for a in range(0, k, step)]
    if n > k * w:  # int32 sum promotes to int64 = a full copy,
        parts.append(t[k * w :].to(torch.int64).sum().view(1))  # so slice it (pool is ~66GB)
    return torch.cat(parts)


def _views():
    """Registered layer caches (debugging)"""
    out = []
    for o, c in sorted(_REG.items()):
        es = c.element_size()
        out.append((o, c, c.untyped_storage().data_ptr(), c.data_ptr(), c.stride(0) * es, c.shape[0]))
    return out


def _check(dec, buf, nd, M, gs, ge, pend, idx, go):
    torch.cuda.synchronize()
    slvs = []
    for p in pend:
        sl = p[1][:nd].long()
        slvs.append(sl[sl >= 0])
    sts = {}
    for _, c, sb, *_ in _views():
        sts.setdefault(sb, c.untyped_storage())
    for p in pend:
        sts.setdefault(p[0].untyped_storage().data_ptr(), p[0].untyped_storage())
    cs0 = {sb: _csum(st) for sb, st in sts.items()}
    orig = [p[0][sv].clone() for p, sv in zip(pend, slvs)]
    go()
    torch.cuda.synchronize()
    allow = {sb: torch.zeros_like(v, dtype=torch.bool) for sb, v in cs0.items()}
    for jl, p in enumerate(pend):
        c = p[0]
        sb, es = c.untyped_storage().data_ptr(), c.element_size()
        rowb = dec.t.RT[gs + jl] * (dec.P + dec.N + 1) * es
        for sv in slvs[jl].tolist():
            a = c.data_ptr() + sv * c.stride(0) * es - sb
            allow[sb][a // _CH : (a + rowb - 1) // _CH + 1] = True
    unexp, ex = 0, []
    for sb, st in sts.items():
        ch = _csum(st) != cs0[sb]
        bad = (ch & ~allow[sb]).nonzero().flatten().tolist()
        unexp += len(bad)
        for b in bad[:4]:
            addr = sb + b * _CH
            hit = []
            for o, c, vsb, vb, sbytes, ns in _views():
                if vsb != sb or sbytes == 0:
                    continue
                off = addr - vb
                if 0 <= off < ns * sbytes:
                    hit.append(f"L{o}/slot{off // sbytes}")
            ex.append(f"chunk{b}->" + (",".join(hit[:3]) if hit else "outside all views"))
    newv = [p[0][sv].clone() for p, sv in zip(pend, slvs)]
    for p, sv, ov in zip(pend, slvs, orig):
        p[0][sv] = ov
    dec.k23 = False
    dec._truncate(buf, nd, M, gs, ge)
    dec.k23 = True
    torch.cuda.synchronize()
    Z = torch.randn(dec.N, 4, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5))
    per_layer, worst = [], 0.0
    for jl, p in enumerate(pend):
        o = gs + jl
        ya, yb = _probe(p[0][slvs[jl]].clone(), o, dec, Z), _probe(newv[jl], o, dec, Z)
        rel = (ya - yb).norm(dim=(2, 3)) / (ya.norm(dim=(2, 3)) + 1e-6)  # (slots, H)
        worst = max(worst, rel.max().item())
        worst_h = int(rel.max(0).values.argmax().item())
        per_layer.append(
            f"L{o}:max {rel.max().item():.1e} (h{worst_h} r{dec.t.ranks[o][worst_h]}) "
            f"bad {int((rel > 1e-2).sum().item())}/{rel.numel()}"
        )
    print(
        f"[K23-LIVE] #{_NCHK[0]} nd={nd} grp {gs}-{ge - 1} first slot per layer {[int(sv[0]) for sv in slvs]} "
        f"| unexpected changed 64KB chunks {unexp} {ex[:4]} | worst {worst:.1e}",
        flush=True,
    )
    print(f"[K23-LIVE]    " + " | ".join(per_layer), flush=True)
    _NCHK[0] += 1


def init_k23(dec, sweeps=6):
    """Initialization; HR_K23_INIT selects partial setups for debugging"""
    import time

    mode = os.environ.get("HR_K23_INIT", "full")
    t0 = time.time()
    capturing = torch.cuda.is_current_stream_capturing()
    mb = int(os.environ.get("HR_DBG_CUPYMEM", "0"))
    if mb:
        dec._dbg_mem = cp.zeros(mb << 18, dtype=cp.float32)
    sl = float(os.environ.get("HR_DBG_SLEEP", "0"))
    if sl:
        time.sleep(sl)
    if mode == "full":
        _init_k23_full(dec, sweeps)
    else:
        dec.k23 = False
        if mode in ("compile", "part"):
            kind = ["t" if n <= TMAXN else "p" for n in dec.nsz]
            names = []
            for n, k in zip(dec.nsz, kind):
                names.append(f"hr_j23t<{n},{sweeps}>" if k == "t" else f"hr_j23p<{_even(n)},{sweeps}>")
                for it in ITS:
                    for v in ("true", "false"):
                        names.append(
                            f"hr_k23t<{n},{sweeps},{it},{v}>"
                            if k == "t"
                            else f"hr_k23p<{_even(n)},{sweeps},{it},{n},{v}>"
                        )
                        names.append(f"hr_k3g<{n},{it},{v}>")
            names = sorted(set(names))
            mod = cp.RawModule(code=K23_SRC, options=("-std=c++14", "--fmad=false"), name_expressions=names)
            dec._dbg_mod, dec._dbg_fns = mod, {nm: mod.get_function(nm) for nm in names}
            if mode == "part":
                table = []
                for S in sorted({_even(n) for n, k in zip(dec.nsz, kind) if k == "p"}):
                    table += _part(S)
                if table:
                    cp.ndarray((len(table),), cp.int32, mod.get_global("PART"))[...] = cp.asarray(
                        table, dtype=cp.int32
                    )
    torch.cuda.synchronize()
    print(
        f"[K23-INIT] mode={mode} capturing={capturing} k23={dec.k23} init {time.time() - t0:.1f}s "
        f"cupymem={mb}MiB sleep={sl}s",
        flush=True,
    )
