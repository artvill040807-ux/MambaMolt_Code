#!/usr/bin/env python3
"""One-sided Jacobi SVD of the core matrix, one CUDA thread per matrix."""

import glob, os, shutil, sys

os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
import torch

KSRC = r'''
template <int NN, int SWEEPS>
__global__ void __launch_bounds__(64) jacobi_tpm(const float* __restrict__ Win, float* __restrict__ Uo,
                                                 float* __restrict__ Ro, float* __restrict__ So, int M) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M) return;
  float W[NN][NN], R[NN][NN];
#pragma unroll
  for (int r = 0; r < NN; r++)
#pragma unroll
    for (int c = 0; c < NN; c++) {
      W[r][c] = Win[(r * NN + c) * M + i];
      R[r][c] = (r == c) ? 1.f : 0.f;
    }
#pragma unroll 1
  for (int s = 0; s < SWEEPS; s++) {
#pragma unroll
    for (int p = 0; p < NN - 1; p++) {
#pragma unroll
      for (int q = p + 1; q < NN; q++) {
        float al = 0.f, be = 0.f, ga = 0.f;
#pragma unroll
        for (int r = 0; r < NN; r++) {
          al = fmaf(W[r][p], W[r][p], al);
          be = fmaf(W[r][q], W[r][q], be);
          ga = fmaf(W[r][p], W[r][q], ga);
        }
        bool rot = fabsf(ga) > 1e-36f;
        float zeta = (be - al) / (2.f * (rot ? ga : 1.f));
        float t = copysignf(1.f, zeta) / (fabsf(zeta) + sqrtf(1.f + zeta * zeta));
        float cs = rsqrtf(1.f + t * t);
        float sn = cs * t;
        cs = rot ? cs : 1.f;
        sn = rot ? sn : 0.f;
#pragma unroll
        for (int r = 0; r < NN; r++) {
          float wp = W[r][p], wq = W[r][q];
          W[r][p] = cs * wp - sn * wq;
          W[r][q] = sn * wp + cs * wq;
          float rp = R[r][p], rq = R[r][q];
          R[r][p] = cs * rp - sn * rq;
          R[r][q] = sn * rp + cs * rq;
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < NN; c++) {
    float n2 = 0.f;
#pragma unroll
    for (int r = 0; r < NN; r++) n2 = fmaf(W[r][c], W[r][c], n2);
    float sv = sqrtf(n2);
    float inv = sv > 0.f ? 1.f / sv : 0.f;
    So[c * M + i] = sv;
#pragma unroll
    for (int r = 0; r < NN; r++) {
      Uo[(r * NN + c) * M + i] = W[r][c] * inv;
      Ro[(r * NN + c) * M + i] = R[r][c];
    }
  }
}
'''


def alloc(W):
    M = W.shape[1]
    return M, torch.empty_like(W), torch.empty_like(W), torch.empty(9, M, device=W.device, dtype=W.dtype)


def build():
    from torch.utils.cpp_extension import CUDA_HOME

    nvcc = shutil.which("nvcc") or (CUDA_HOME and os.path.exists(os.path.join(CUDA_HOME, "bin", "nvcc")))
    if nvcc and shutil.which("ninja"):
        from torch.utils.cpp_extension import load_inline

        wrapper = (
            r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
'''
            + KSRC
            + r'''
std::vector<torch::Tensor> jacobi9(torch::Tensor W, int64_t sweeps) {
  TORCH_CHECK(W.is_cuda() && W.scalar_type() == torch::kFloat32 && W.is_contiguous() && W.size(0) == 81);
  TORCH_CHECK(sweeps == 6, "prototype: sweeps=6 only");
  int M = W.size(1);
  auto Uc = torch::empty_like(W); auto R = torch::empty_like(W);
  auto S = torch::empty({9, M}, W.options());
  int th = 64, bl = (M + th - 1) / th;
  jacobi_tpm<9, 6><<<bl, th, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), Uc.data_ptr<float>(), R.data_ptr<float>(), S.data_ptr<float>(), M);
  return {Uc, R, S};
}
'''
        )
        print("[build] torch load_inline (nvcc). ptxas -v below: check 'spill stores/loads'", flush=True)
        ext = load_inline(
            name="jacobi_tpm_ext",
            cpp_sources="std::vector<torch::Tensor> jacobi9(torch::Tensor W, int64_t sweeps);",
            cuda_sources=wrapper,
            functions=["jacobi9"],
            extra_cuda_cflags=["-O3", "-Xptxas=-v", "-lineinfo"],
            verbose=True,
        )
        return (lambda W: ext.jacobi9(W, 6)), "nvcc (see ptxas lines)"
    import cupy as cp

    print(
        f"[build] CuPy NVRTC (CUDA_HOME={CUDA_HOME}, nvcc={nvcc}, ninja={shutil.which('ninja')})", flush=True
    )
    mod = cp.RawModule(code=KSRC, options=("-std=c++14",), name_expressions=["jacobi_tpm<9,6>"])
    fn = mod.get_function("jacobi_tpm<9,6>")
    info = f"regs/thread={fn.num_regs} local(spill) bytes/thread={fn.local_size_bytes}"

    def run(W):
        M, Uc, R, S = alloc(W)
        st = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        with st:
            fn(
                ((M + 63) // 64,),
                (64,),
                (cp.asarray(W), cp.asarray(Uc), cp.asarray(R), cp.asarray(S), cp.int32(M)),
            )
        return Uc, R, S

    return run, info


jacobi9, binfo = build()
print(f"[build] {binfo}", flush=True)

dev = "cuda"
torch.manual_seed(0)


def rand_W(M):
    dg = torch.sort(torch.rand(M, 9, device=dev) * 5, dim=-1, descending=True)[0]
    dg[:, 8] = 0
    a = torch.randn(M, 9, device=dev) * 0.3
    b = torch.randn(M, 9, device=dev) * 0.5
    return torch.diag_embed(dg) + a[:, :, None] * b[:, None, :]


files = sorted(glob.glob(os.path.expanduser("results/k_dump/*.pt")))
Ks = []
for f in files:
    d = torch.load(f, map_location="cpu")
    if isinstance(d, dict) and "K" in d:
        Ks += [x.reshape(-1, 9, 9).float() for x in d["K"]]
if Ks:
    Wacc = torch.cat(Ks)[:300000].to(dev)
    src = f"real decode K ({', '.join(os.path.basename(f) for f in files)})"
else:
    Wacc = rand_W(100000)
    src = "RANDOM (no K in k_dump) -> accuracy criterion NOT evaluated on real K"
M = Wacc.shape[0]
Uc, R, S = jacobi9(Wacc.reshape(M, 81).t().contiguous())
torch.cuda.synchronize()
Uc = Uc.t().reshape(M, 9, 9)
R = R.t().reshape(M, 9, 9)
S = S.t()
sv_ref = torch.linalg.svdvals(Wacc.double()).float()
sv_t = torch.sort(S, dim=-1, descending=True)[0]
s1 = sv_ref[:, :1].clamp(min=1e-30)
e_sig = ((sv_t[:, :8] - sv_ref[:, :8]).abs() / s1).amax(-1)
rec = Uc @ torch.diag_embed(S) @ R.transpose(-1, -2)
e_rec = torch.linalg.matrix_norm(rec - Wacc) / torch.linalg.matrix_norm(Wacc).clamp(min=1e-30)
e_or = (R.transpose(-1, -2) @ R - torch.eye(9, device=dev)).abs().amax((-1, -2))
ok_acc = bool(e_sig.max() <= 5e-4 and e_rec.max() <= 5e-4)
print(f"\n[accuracy] {src}, {M} matrices, cyclic 6 sweeps")
print(f"  top-8 sigma err / sigma1 : max {e_sig.max():.2e}  p99 {e_sig.quantile(0.99):.2e}")
print(f"  reconstruction rel err   : max {e_rec.max():.2e}  p99 {e_rec.quantile(0.99):.2e}")
print(f"  R orthogonality          : max {e_or.max():.2e}")
print(f"  -> {'PASS' if ok_acc else 'FAIL'} (criterion 5e-4)")

import rankk_triton_h as RT

k, P, N, H, GS = 8, 64, 128, 128, 6


def ev_time(fn, it=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / it


print(f"\n[timing] per 6-layer group, ms (x4 = per token)")
print(f"  {'B':>3} | {'v2 full':>8} | {'K2 only':>8} | K2/v2")
ok_spd = True
for B in (1, 16, 64):
    Mg = GS * B * H
    Wt = rand_W(Mg).reshape(Mg, 81).t().contiguous()
    U = torch.linalg.qr(torch.randn(Mg, P, k, device=dev))[0].transpose(-1, -2).contiguous().half()
    V = torch.linalg.qr(torch.randn(Mg, N, k, device=dev))[0].transpose(-1, -2).contiguous().half()
    Sg = (torch.rand(Mg, k, device=dev) * 5).half()
    Pb, Qb = torch.randn(Mg, P, device=dev) * 0.3, torch.randn(Mg, N, device=dev) * 0.5
    Db = 0.5 + 0.5 * torch.rand(Mg, device=dev)
    t_v2 = ev_time(lambda: RT.trunc_inplace(U, Sg, V, Pb, Qb, Db, k, 6))
    t_k2 = ev_time(lambda: jacobi9(Wt))
    r = t_k2 / t_v2
    if B >= 16:
        ok_spd &= r <= 0.25
    print(f"  {B:3d} | {t_v2:8.3f} | {t_k2:8.3f} | {r:5.2f}")
print(f"  -> speed {'PASS' if ok_spd else 'FAIL'} (criterion: K2/v2 <= 0.25 at B>=16)")
