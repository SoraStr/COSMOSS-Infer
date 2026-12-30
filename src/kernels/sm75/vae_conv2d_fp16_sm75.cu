// Turing (sm_75) FP16 Tensor Core implicit-GEMM convolutions for the FLUX.2 VAE decoder and encoder.
//
// Built in mossinfer_sm75 with CUDA_ARCHITECTURES 75-real ONLY (never compiled for sm_70 Volta, which lacks
// mma.sync.aligned.m16n8k8). Replaces the fp32 SIMT convolutions on Turing for all heavy layers (C % 8 == 0 and
// K >= 32, covering >99.5% of FLUX.2 VAE MACs; narrow layers like conv_out K = 3 stay on fp32 SIMT).
//
// Design:
//   - Zero extra device workspace: fp32 activations (NHWC) and weights (KRSC) are converted on the fly to fp16
//     (clamped to [-65504, 65504] to prevent finite-outlier inf) while staging into 11 KiB of shared memory.
//   - Accumulates in IEEE fp32 via Turing's `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`, adds fp32 bias then
//     optional fp32 residual (matching BiasThenResidual rounding order), and writes fp32 directly to `y`.
//   - Pixel-linearized M tiling (BM = 64, BN = 64, BK = 32, 4 warps = 128 threads): works identically on full images
//     and thin exact-tiled row bands (flux2_vae_tiled.cpp), preserving per-pixel K accumulation invariance!
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "core/cuda_check.h"
#include "kernels/sm75/sm75.h"

namespace mi::kernels::sm75 {
namespace {

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 32;
constexpr int kStride = kBK + 8;  // 40 halves (80 B) -> avoids shared-memory bank conflicts on 32-bit MMA loads
constexpr int kThreads = 128;     // 4 warps (2x2 warp grid: each warp owns 32 pixels x 32 output channels)

__device__ __forceinline__ float clamp_f16(float v) { return fminf(fmaxf(v, -65504.f), 65504.f); }

__device__ __forceinline__ std::uint32_t load_u32(const void* p) {
  return *static_cast<const std::uint32_t*>(p);
}

// Turing m16n8k8 fp16 -> fp32 MMA (exact same PTX instruction & fragment mapping as attention_sm75.cu).
__device__ __forceinline__ void mma_m16n8k8(float (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b));
}

template <int kStrideHW>
__global__ void conv2d_f16tc_sm75_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         const float* __restrict__ bias, const float* __restrict__ residual,
                                         float* __restrict__ y, int N, int H, int W, int C, int K, int R, int P,
                                         int Q) {
  __shared__ __align__(16) __half As[kBM][kStride];
  __shared__ __align__(16) __half Bs[kBN][kStride];
  __shared__ int sm_n[kBM];
  __shared__ int sm_oy[kBM];
  __shared__ int sm_ox[kBM];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;  // 0..1 -> M rows [warp_m*32 .. +31]
  const int warp_n = warp & 1;   // 0..1 -> N cols [warp_n*32 .. +31]
  const int group = lane >> 2;   // 0..7
  const int tig = lane & 3;      // 0..3

  const std::int64_t pq = static_cast<std::int64_t>(P) * Q;
  const std::int64_t M = static_cast<std::int64_t>(N) * pq;
  const std::int64_t m0 = static_cast<std::int64_t>(blockIdx.x) * kBM;
  const int k0 = static_cast<int>(blockIdx.y) * kBN;
  const int pad = (kStrideHW == 1) ? ((R - 1) / 2) : 0;

  // Precompute (n, oy, ox) for all 64 output pixels once so the inner (r, s, c0) loop does zero integer division.
  if (tid < kBM) {
    const std::int64_t mg = m0 + tid;
    if (mg < M) {
      const int n_idx = static_cast<int>(mg / pq);
      const int rem = static_cast<int>(mg - static_cast<std::int64_t>(n_idx) * pq);
      sm_n[tid] = n_idx;
      sm_oy[tid] = rem / Q;
      sm_ox[tid] = rem - sm_oy[tid] * Q;
    } else {
      sm_n[tid] = -1;
      sm_oy[tid] = 0;
      sm_ox[tid] = 0;
    }
  }
  __syncthreads();

  // 2x4 grid of m16n8k8 accumulators per warp (32 fp32 registers/thread).
  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.f;
      acc[mi][ni][1] = 0.f;
      acc[mi][ni][2] = 0.f;
      acc[mi][ni][3] = 0.f;
    }
  }

  const std::int64_t hw_stride = static_cast<std::int64_t>(H) * W;
  for (int r = 0; r < R; ++r) {
    for (int s = 0; s < R; ++s) {
      for (int c0 = 0; c0 < C; c0 += kBK) {
        // Stage As[64][32] and Bs[64][32] via 4 float4 loads per thread -> fp16 half2 stores into shared memory.
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int vec_idx = tid + it * kThreads;  // 0..511
          const int row = vec_idx >> 3;             // 0..63
          const int c4 = (vec_idx & 7) << 2;        // 0, 4, ..., 28
          const int gc = c0 + c4;

          __half2* a_dst = reinterpret_cast<__half2*>(&As[row][c4]);
          const int n_idx = sm_n[row];
          if (n_idx >= 0 && gc < C) {
            const int gy = (kStrideHW == 1) ? (sm_oy[row] - pad + r) : (sm_oy[row] * 2 + r);
            const int gx = (kStrideHW == 1) ? (sm_ox[row] - pad + s) : (sm_ox[row] * 2 + s);
            if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
              const std::int64_t x_off =
                  ((static_cast<std::int64_t>(n_idx) * hw_stride + static_cast<std::int64_t>(gy) * W + gx) * C) + gc;
              const float4 xv = *reinterpret_cast<const float4*>(&x[x_off]);
              a_dst[0] = __floats2half2_rn(clamp_f16(xv.x), clamp_f16(xv.y));
              a_dst[1] = __floats2half2_rn(clamp_f16(xv.z), clamp_f16(xv.w));
            } else {
              a_dst[0] = __floats2half2_rn(0.f, 0.f);
              a_dst[1] = __floats2half2_rn(0.f, 0.f);
            }
          } else {
            a_dst[0] = __floats2half2_rn(0.f, 0.f);
            a_dst[1] = __floats2half2_rn(0.f, 0.f);
          }

          __half2* b_dst = reinterpret_cast<__half2*>(&Bs[row][c4]);
          const int kch = k0 + row;
          if (kch < K && gc < C) {
            const std::int64_t w_off = (((static_cast<std::int64_t>(kch) * R + r) * R + s) * C) + gc;
            const float4 wv = *reinterpret_cast<const float4*>(&w[w_off]);
            b_dst[0] = __floats2half2_rn(clamp_f16(wv.x), clamp_f16(wv.y));
            b_dst[1] = __floats2half2_rn(clamp_f16(wv.z), clamp_f16(wv.w));
          } else {
            b_dst[0] = __floats2half2_rn(0.f, 0.f);
            b_dst[1] = __floats2half2_rn(0.f, 0.f);
          }
        }
        __syncthreads();

        // 4 K-steps of 8 -> 32 m16n8k8 Tensor Core MMAs per warp.
#pragma unroll
        for (int ki = 0; ki < kBK / 8; ++ki) {
          const int k_off = ki * 8 + tig * 2;
          std::uint32_t a_frag[2][2];
          std::uint32_t b_frag[4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int mr = warp_m * 32 + mi * 16 + group;
            a_frag[mi][0] = load_u32(&As[mr][k_off]);
            a_frag[mi][1] = load_u32(&As[mr + 8][k_off]);
          }
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int nr = warp_n * 32 + ni * 8 + group;
            b_frag[ni] = load_u32(&Bs[nr][k_off]);
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
              mma_m16n8k8(acc[mi][ni], a_frag[mi][0], a_frag[mi][1], b_frag[ni]);
            }
          }
        }
        __syncthreads();
      }
    }
  }

  // Epilogue: (acc + bias) + residual in fp32 (exact BiasThenResidual order).
  const bool even_k = (K & 1) == 0;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const std::int64_t mg = m0 + warp_m * 32 + mi * 16 + group + q * 8;
      if (mg >= M) continue;
      const std::int64_t out_base = mg * K;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int kc0 = k0 + warp_n * 32 + ni * 8 + tig * 2;
        if (kc0 >= K) continue;
        float v0 = acc[mi][ni][q * 2 + 0] + bias[kc0];
        if (even_k && kc0 + 1 < K) {
          float v1 = acc[mi][ni][q * 2 + 1] + bias[kc0 + 1];
          if (residual != nullptr) {
            const float2 r2 = *reinterpret_cast<const float2*>(&residual[out_base + kc0]);
            v0 += r2.x;
            v1 += r2.y;
          }
          *reinterpret_cast<float2*>(&y[out_base + kc0]) = make_float2(v0, v1);
        } else {
          if (residual != nullptr) v0 += residual[out_base + kc0];
          y[out_base + kc0] = v0;
          if (kc0 + 1 < K) {
            float v1 = acc[mi][ni][q * 2 + 1] + bias[kc0 + 1];
            if (residual != nullptr) v1 += residual[out_base + kc0 + 1];
            y[out_base + kc0 + 1] = v1;
          }
        }
      }
    }
  }
}

bool force_fp32_env() {
  static const bool forced = [] {
    const char* env = std::getenv("MOSSINFER_SM75_VAE_FP32");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
  }();
  return forced;
}

}  // namespace

bool vae_use_fp16tc(const Tensor& x, const Tensor& w) {
  if (force_fp32_env()) return false;
  const int C = static_cast<int>(x.dim(3));
  const int K = static_cast<int>(w.dim(0));
  if (C < 8 || (C % 8) != 0 || K < 32) return false;
  const auto aligned16 = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; };
  return aligned16(x.data) && aligned16(w.data);
}

void vae_conv2d_fp16tc(const Tensor& x, const Tensor& w, const Tensor& bias, const Tensor* residual, const Tensor& y,
                       cudaStream_t stream) {
  const int N = static_cast<int>(x.dim(0));
  const int H = static_cast<int>(x.dim(1));
  const int W = static_cast<int>(x.dim(2));
  const int C = static_cast<int>(x.dim(3));
  const int K = static_cast<int>(w.dim(0));
  const int R = static_cast<int>(w.dim(1));
  const std::int64_t M = static_cast<std::int64_t>(N) * H * W;
  if (M == 0 || K == 0) return;
  const dim3 grid(static_cast<unsigned>((M + kBM - 1) / kBM), static_cast<unsigned>((K + kBN - 1) / kBN), 1u);
  conv2d_f16tc_sm75_kernel<1><<<grid, kThreads, 0, stream>>>(
      x.ptr<float>(), w.ptr<float>(), bias.ptr<float>(), residual != nullptr ? residual->ptr<float>() : nullptr,
      y.ptr<float>(), N, H, W, C, K, R, H, W);
  MI_CUDA_CHECK_LAUNCH();
}

void vae_conv2d_down_fp16tc(const Tensor& x, const Tensor& w, const Tensor& bias, const Tensor& y,
                            cudaStream_t stream) {
  const int N = static_cast<int>(x.dim(0));
  const int H = static_cast<int>(x.dim(1));
  const int W = static_cast<int>(x.dim(2));
  const int C = static_cast<int>(x.dim(3));
  const int K = static_cast<int>(w.dim(0));
  const int P = static_cast<int>(y.dim(1));
  const int Q = static_cast<int>(y.dim(2));
  const std::int64_t M = static_cast<std::int64_t>(N) * P * Q;
  if (M == 0 || K == 0) return;
  const dim3 grid(static_cast<unsigned>((M + kBM - 1) / kBM), static_cast<unsigned>((K + kBN - 1) / kBN), 1u);
  conv2d_f16tc_sm75_kernel<2><<<grid, kThreads, 0, stream>>>(x.ptr<float>(), w.ptr<float>(), bias.ptr<float>(),
                                                             nullptr, y.ptr<float>(), N, H, W, C, K, 3, P, Q);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::sm75
