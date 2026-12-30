// CUDA kernels for the native SEFT-COMB v8.2 text encoder (see seft_comb_kernels.h).
#include "models/qwen35_text/seft_comb_kernels.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_check.h"

namespace mi::qwen35_text::seft_kernels {
namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument("seft_comb_kernels: " + msg);
}

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ int find_seq(const int* __restrict__ cu, int num_seqs, int t, int& start, int& len) {
  int seq = 0;
  for (int s = 1; s < num_seqs; ++s) {
    if (t >= cu[s]) seq = s;
  }
  start = cu[seq];
  len = cu[seq + 1] - start;
  return seq;
}

// 1-centered RMSNorm over rows [R0, R1, D] (for 2D tensors, R1 = 1, stride1 = 0).
template <bool kWeightF32>
__global__ void rms_norm_1c_kernel(const __nv_bfloat16* __restrict__ x, std::int64_t x_s0, std::int64_t x_s1,
                                   const void* __restrict__ w_raw, __nv_bfloat16* __restrict__ out,
                                   std::int64_t o_s0, std::int64_t o_s1, std::int64_t r1, int d, float eps) {
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t i0 = row / r1;
  const std::int64_t i1 = row - i0 * r1;
  const __nv_bfloat16* xr = x + i0 * x_s0 + i1 * x_s1;
  __nv_bfloat16* yr = out + i0 * o_s0 + i1 * o_s1;

  float sum = 0.0f;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float v = bf(xr[c]);
    sum = fmaf(v, v, sum);
  }
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  sum = warp_sum(sum);
  if (lane == 0) smem[warp] = sum;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = lane < nwarps ? smem[lane] : 0.0f;
    total = warp_sum(total);
    if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(d) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float wv = kWeightF32 ? static_cast<const float*>(w_raw)[c] : bf(static_cast<const __nv_bfloat16*>(w_raw)[c]);
    yr[c] = __float2bfloat16_rn(bf(xr[c]) * inv * wv);
  }
}

__global__ void rope_1d_table_kernel(float* __restrict__ sin_out, float* __restrict__ cos_out, int max_len, int half,
                                     float base) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(max_len) * half) return;
  const int pos = static_cast<int>(idx / half);
  const int j = static_cast<int>(idx % half);
  const float inv_freq = powf(base, -static_cast<float>(j) / static_cast<float>(half));
  const float angle = static_cast<float>(pos) * inv_freq;
  float s = 0.0f, c = 0.0f;
  sincosf(angle, &s, &c);
  sin_out[idx] = s;
  cos_out[idx] = c;
}

__global__ void rope_1d_apply_kernel(const __nv_bfloat16* __restrict__ x, std::int64_t x_s0, std::int64_t x_s1,
                                     const float* __restrict__ sin_half, const float* __restrict__ cos_half,
                                     const int* __restrict__ cu, int num_seqs, int tokens, int heads, int half,
                                     __nv_bfloat16* __restrict__ out, std::int64_t o_s0, std::int64_t o_s1) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t per_tok = static_cast<std::int64_t>(heads) * half;
  if (idx >= static_cast<std::int64_t>(tokens) * per_tok) return;
  const int t = static_cast<int>(idx / per_tok);
  const std::int64_t rem = idx - static_cast<std::int64_t>(t) * per_tok;
  const int h = static_cast<int>(rem / half);
  const int j = static_cast<int>(rem % half);
  int start = 0, len = 0;
  find_seq(cu, num_seqs, t, start, len);
  const int pos = t - start;
  const std::int64_t tbl = static_cast<std::int64_t>(pos) * half + j;
  const float s = sin_half[tbl];
  const float c = cos_half[tbl];
  const __nv_bfloat16* xr = x + static_cast<std::int64_t>(t) * x_s0 + static_cast<std::int64_t>(h) * x_s1;
  __nv_bfloat16* yr = out + static_cast<std::int64_t>(t) * o_s0 + static_cast<std::int64_t>(h) * o_s1;
  const float a = bf(xr[j]);
  const float b = bf(xr[j + half]);
  yr[j] = __float2bfloat16_rn(a * c - b * s);
  yr[j + half] = __float2bfloat16_rn(b * c + a * s);
}

// Warp-per-query-row exact fp32 online-softmax SDPA for head_dim == 128 (32 lanes x 4 floats = 128).
// Works on every GPU (zero shared memory, coalesced 8-byte uint2 loads per lane).
template <bool kAntiCausal>
__global__ void sdpa_varlen_hdim128_kernel(const __nv_bfloat16* __restrict__ q, std::int64_t q_s0, std::int64_t q_s1,
                                           const __nv_bfloat16* __restrict__ k, std::int64_t k_s0, std::int64_t k_s1,
                                           const __nv_bfloat16* __restrict__ v, std::int64_t v_s0, std::int64_t v_s1,
                                           const int* __restrict__ cu, int num_seqs, int tokens, int heads, float scale,
                                           __nv_bfloat16* __restrict__ out, std::int64_t o_s0, std::int64_t o_s1) {
  constexpr int kWarpsPerBlock = 4;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::int64_t row_idx = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  if (row_idx >= static_cast<std::int64_t>(tokens) * heads) return;
  const int t = static_cast<int>(row_idx / heads);
  const int h = static_cast<int>(row_idx - static_cast<std::int64_t>(t) * heads);

  int start = 0, len = 0;
  find_seq(cu, num_seqs, t, start, len);
  const int local_i = t - start;
  const int j_begin = kAntiCausal ? (start + local_i) : start;
  const int j_end = start + len;

  const __nv_bfloat16* q_ptr = q + static_cast<std::int64_t>(t) * q_s0 + static_cast<std::int64_t>(h) * q_s1 + lane * 4;
  const uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr);
  const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
  float qv[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) qv[e] = bf(qb[e]) * scale;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m = 0.0f;
  float l = 0.0f;

  const std::int64_t h_k_off = static_cast<std::int64_t>(h) * k_s1 + lane * 4;
  const std::int64_t h_v_off = static_cast<std::int64_t>(h) * v_s1 + lane * 4;
  for (int j = j_begin; j < j_end; ++j) {
    const uint2 k_raw = *reinterpret_cast<const uint2*>(k + static_cast<std::int64_t>(j) * k_s0 + h_k_off);
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) dot = fmaf(qv[e], bf(kb[e]), dot);
    const float score = warp_sum(dot);

    const float m_new = (j == j_begin) ? score : fmaxf(m, score);
    const float alpha = (j == j_begin) ? 0.0f : expf(m - m_new);
    const float p = (j == j_begin) ? 1.0f : expf(score - m_new);
    l = fmaf(l, alpha, p);

    const uint2 v_raw = *reinterpret_cast<const uint2*>(v + static_cast<std::int64_t>(j) * v_s0 + h_v_off);
    const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&v_raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] = fmaf(acc[e], alpha, p * bf(vb[e]));
    m = m_new;
  }

  const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
  uint2 o_raw;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o_raw);
#pragma unroll
  for (int e = 0; e < 4; ++e) ob[e] = __float2bfloat16_rn(acc[e] * inv_l);
  *reinterpret_cast<uint2*>(out + static_cast<std::int64_t>(t) * o_s0 + static_cast<std::int64_t>(h) * o_s1 + lane * 4) =
      o_raw;
}

__global__ void gated_tanh_residual_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                           const float* __restrict__ gate, __nv_bfloat16* __restrict__ out,
                                           std::int64_t total, int c_dim) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % c_dim);
  const float g = tanhf(gate[c]);
  out[idx] = __float2bfloat16_rn(fmaf(g, bf(y[idx]), bf(x[idx])));
}

__global__ void silu_mul_split2_kernel(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out,
                                       std::int64_t tokens, int hidden) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tokens * hidden) return;
  const std::int64_t t = idx / hidden;
  const int c = static_cast<int>(idx - t * hidden);
  const std::int64_t row = t * (2 * static_cast<std::int64_t>(hidden));
  const float g = bf(gu[row + c]);
  const float u = bf(gu[row + hidden + c]);
  const float sg = bf(__float2bfloat16_rn(g / (1.0f + expf(-g))));
  out[idx] = __float2bfloat16_rn(sg * u);
}

__global__ void pyramid_weighted_accum_kernel(const __nv_bfloat16* __restrict__ src, float weight,
                                              float* __restrict__ accum, std::int64_t total, bool first) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float v = weight * bf(src[idx]);
  accum[idx] = first ? v : (accum[idx] + v);
}

__global__ void readout_add_role_emb_kernel(const __nv_bfloat16* __restrict__ h, const int* __restrict__ roles,
                                            const __nv_bfloat16* __restrict__ emb, __nv_bfloat16* __restrict__ out,
                                            std::int64_t tokens, int dim) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tokens * dim) return;
  const std::int64_t t = idx / dim;
  const int c = static_cast<int>(idx - t * dim);
  const int r = roles[t];
  out[idx] = __float2bfloat16_rn(bf(h[idx]) + bf(emb[static_cast<std::int64_t>(r) * dim + c]));
}

__global__ void readout_apply_role_prior_kernel(const __nv_bfloat16* __restrict__ pred, const int* __restrict__ roles,
                                                const float* __restrict__ mean, const float* __restrict__ scale,
                                                __nv_bfloat16* __restrict__ out, std::int64_t tokens, int out_dim) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tokens * out_dim) return;
  const std::int64_t t = idx / out_dim;
  const int c = static_cast<int>(idx - t * out_dim);
  const int r = roles[t];
  out[idx] = __float2bfloat16_rn(fmaf(bf(pred[idx]), scale[r], mean[static_cast<std::int64_t>(r) * out_dim + c]));
}

__global__ void add_residual_f32_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ delta,
                                        __nv_bfloat16* __restrict__ out, std::int64_t total, int cols,
                                        bool broadcast) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::int64_t d_idx = broadcast ? (idx % cols) : idx;
  out[idx] = __float2bfloat16_rn(bf(x[idx]) + delta[d_idx]);
}

}  // namespace

void rms_norm_1c(const Tensor& x, const Tensor& weight, const Tensor& out, cudaStream_t stream, float eps) {
  require(x.device == Device::kCUDA && out.device == Device::kCUDA && weight.device == Device::kCUDA,
          "rms_norm_1c requires CUDA tensors");
  require(x.dtype == DType::kBF16 && out.dtype == DType::kBF16 && (weight.dtype == DType::kF32 || weight.dtype == DType::kBF16),
          "rms_norm_1c dtype mismatch");
  require((x.rank == 2 || x.rank == 3) && out.rank == x.rank, "rms_norm_1c rank must be 2 or 3");
  const int d = static_cast<int>(x.dim(x.rank - 1));
  require(x.stride[x.rank - 1] == 1 && out.stride[out.rank - 1] == 1, "rms_norm_1c last dim must be contiguous");
  require(weight.is_contiguous() && weight.numel() == d, "rms_norm_1c weight must be contiguous [D]");
  const std::int64_t r0 = x.dim(0);
  const std::int64_t r1 = x.rank == 3 ? x.dim(1) : 1;
  require(out.dim(0) == r0 && (x.rank == 2 || out.dim(1) == r1) && out.dim(out.rank - 1) == d,
          "rms_norm_1c shape mismatch");
  const std::int64_t rows = r0 * r1;
  if (rows == 0) return;
  const std::int64_t x_s1 = x.rank == 3 ? x.stride[1] : 0;
  const std::int64_t o_s1 = x.rank == 3 ? out.stride[1] : 0;
  const int threads = d >= 256 ? 256 : 128;
  if (weight.dtype == DType::kF32) {
    rms_norm_1c_kernel<true><<<static_cast<unsigned>(rows), threads, 0, stream>>>(
        x.ptr<__nv_bfloat16>(), x.stride[0], x_s1, weight.data, out.ptr<__nv_bfloat16>(), out.stride[0], o_s1, r1, d,
        eps);
  } else {
    rms_norm_1c_kernel<false><<<static_cast<unsigned>(rows), threads, 0, stream>>>(
        x.ptr<__nv_bfloat16>(), x.stride[0], x_s1, weight.data, out.ptr<__nv_bfloat16>(), out.stride[0], o_s1, r1, d,
        eps);
  }
  MI_CUDA_CHECK_LAUNCH();
}

void rope_1d_table(const Tensor& sin_half, const Tensor& cos_half, float base, cudaStream_t stream) {
  require(sin_half.device == Device::kCUDA && cos_half.device == Device::kCUDA && sin_half.dtype == DType::kF32 &&
              cos_half.dtype == DType::kF32 && sin_half.rank == 2 && cos_half.rank == 2 && sin_half.is_contiguous() &&
              cos_half.is_contiguous() && sin_half.dim(0) == cos_half.dim(0) && sin_half.dim(1) == cos_half.dim(1),
          "rope_1d_table expects contiguous f32 [max_len, half]");
  const int max_len = static_cast<int>(sin_half.dim(0));
  const int half = static_cast<int>(sin_half.dim(1));
  const std::int64_t total = static_cast<std::int64_t>(max_len) * half;
  if (total == 0) return;
  constexpr int kThreads = 256;
  rope_1d_table_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      sin_half.ptr<float>(), cos_half.ptr<float>(), max_len, half, base);
  MI_CUDA_CHECK_LAUNCH();
}

void rope_1d_apply(const Tensor& x, const Tensor& sin_half, const Tensor& cos_half, const Tensor& cu_seqlens,
                   const Tensor& out, cudaStream_t stream) {
  require(x.device == Device::kCUDA && out.device == Device::kCUDA && x.dtype == DType::kBF16 &&
              out.dtype == DType::kBF16 && x.rank == 3 && out.rank == 3 && x.stride[2] == 1 && out.stride[2] == 1,
          "rope_1d_apply expects bf16 [T, H, D] with contiguous last dim");
  require(x.dim(0) == out.dim(0) && x.dim(1) == out.dim(1) && x.dim(2) == out.dim(2) && x.dim(2) % 2 == 0,
          "rope_1d_apply shape mismatch");
  const int half = static_cast<int>(x.dim(2) / 2);
  require(sin_half.dtype == DType::kF32 && cos_half.dtype == DType::kF32 && sin_half.dim(1) == half &&
              cos_half.dim(1) == half && sin_half.is_contiguous() && cos_half.is_contiguous(),
          "rope_1d_apply table shape mismatch");
  require(cu_seqlens.device == Device::kCUDA && cu_seqlens.dtype == DType::kI32 && cu_seqlens.rank == 1 &&
              cu_seqlens.dim(0) >= 2 && cu_seqlens.is_contiguous(),
          "rope_1d_apply bad cu_seqlens");
  const int tokens = static_cast<int>(x.dim(0));
  const int heads = static_cast<int>(x.dim(1));
  const std::int64_t total = static_cast<std::int64_t>(tokens) * heads * half;
  if (total == 0) return;
  constexpr int kThreads = 256;
  rope_1d_apply_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      x.ptr<__nv_bfloat16>(), x.stride[0], x.stride[1], sin_half.ptr<float>(), cos_half.ptr<float>(),
      cu_seqlens.ptr<int>(), static_cast<int>(cu_seqlens.dim(0) - 1), tokens, heads, half, out.ptr<__nv_bfloat16>(),
      out.stride[0], out.stride[1]);
  MI_CUDA_CHECK_LAUNCH();
}

void sdpa_varlen_hdim128(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                         const Tensor& cu_seqlens, bool anti_causal, float scale, cudaStream_t stream) {
  for (const Tensor* t : {&q, &k, &v, &out}) {
    require(t->device == Device::kCUDA && t->dtype == DType::kBF16 && t->rank == 3 && t->dim(2) == 128 &&
                t->stride[2] == 1 && t->stride[0] % 4 == 0 && t->stride[1] % 4 == 0 &&
                reinterpret_cast<std::uintptr_t>(t->data) % 8 == 0,
            "sdpa_varlen_hdim128 expects 8-byte aligned bf16 [T, H, 128]");
  }
  require(q.dim(0) == k.dim(0) && q.dim(0) == v.dim(0) && q.dim(0) == out.dim(0) && q.dim(1) == k.dim(1) &&
              q.dim(1) == v.dim(1) && q.dim(1) == out.dim(1),
          "sdpa_varlen_hdim128 shape mismatch");
  require(cu_seqlens.device == Device::kCUDA && cu_seqlens.dtype == DType::kI32 && cu_seqlens.rank == 1 &&
              cu_seqlens.dim(0) >= 2 && cu_seqlens.is_contiguous(),
          "sdpa_varlen_hdim128 bad cu_seqlens");
  const int tokens = static_cast<int>(q.dim(0));
  const int heads = static_cast<int>(q.dim(1));
  if (tokens == 0) return;
  constexpr int kWarpsPerBlock = 4;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const std::int64_t rows = static_cast<std::int64_t>(tokens) * heads;
  const unsigned blocks = static_cast<unsigned>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const int num_seqs = static_cast<int>(cu_seqlens.dim(0) - 1);
  if (anti_causal) {
    sdpa_varlen_hdim128_kernel<true><<<blocks, kThreads, 0, stream>>>(
        q.ptr<__nv_bfloat16>(), q.stride[0], q.stride[1], k.ptr<__nv_bfloat16>(), k.stride[0], k.stride[1],
        v.ptr<__nv_bfloat16>(), v.stride[0], v.stride[1], cu_seqlens.ptr<int>(), num_seqs, tokens, heads, scale,
        out.ptr<__nv_bfloat16>(), out.stride[0], out.stride[1]);
  } else {
    sdpa_varlen_hdim128_kernel<false><<<blocks, kThreads, 0, stream>>>(
        q.ptr<__nv_bfloat16>(), q.stride[0], q.stride[1], k.ptr<__nv_bfloat16>(), k.stride[0], k.stride[1],
        v.ptr<__nv_bfloat16>(), v.stride[0], v.stride[1], cu_seqlens.ptr<int>(), num_seqs, tokens, heads, scale,
        out.ptr<__nv_bfloat16>(), out.stride[0], out.stride[1]);
  }
  MI_CUDA_CHECK_LAUNCH();
}

void gated_tanh_residual_add(const Tensor& x, const Tensor& y, const Tensor& gate_f32, const Tensor& out,
                             cudaStream_t stream) {
  require(x.device == Device::kCUDA && y.device == Device::kCUDA && out.device == Device::kCUDA &&
              gate_f32.device == Device::kCUDA && x.dtype == DType::kBF16 && y.dtype == DType::kBF16 &&
              out.dtype == DType::kBF16 && gate_f32.dtype == DType::kF32 && x.rank == 2 && y.rank == 2 &&
              out.rank == 2 && x.is_contiguous() && y.is_contiguous() && out.is_contiguous() &&
              gate_f32.is_contiguous() && x.dim(0) == y.dim(0) && x.dim(1) == y.dim(1) && x.dim(0) == out.dim(0) &&
              x.dim(1) == out.dim(1) && gate_f32.numel() == x.dim(1),
          "gated_tanh_residual_add shape/dtype mismatch");
  const std::int64_t total = x.numel();
  if (total == 0) return;
  constexpr int kThreads = 256;
  gated_tanh_residual_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      x.ptr<__nv_bfloat16>(), y.ptr<__nv_bfloat16>(), gate_f32.ptr<float>(), out.ptr<__nv_bfloat16>(), total,
      static_cast<int>(x.dim(1)));
  MI_CUDA_CHECK_LAUNCH();
}

void silu_mul_split2(const Tensor& gate_up, const Tensor& out, cudaStream_t stream) {
  require(gate_up.device == Device::kCUDA && out.device == Device::kCUDA && gate_up.dtype == DType::kBF16 &&
              out.dtype == DType::kBF16 && gate_up.rank == 2 && out.rank == 2 && gate_up.is_contiguous() &&
              out.is_contiguous() && gate_up.dim(0) == out.dim(0) && gate_up.dim(1) == 2 * out.dim(1),
          "silu_mul_split2 expects contiguous bf16 [T, 2H] -> [T, H]");
  const std::int64_t total = out.numel();
  if (total == 0) return;
  constexpr int kThreads = 256;
  silu_mul_split2_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      gate_up.ptr<__nv_bfloat16>(), out.ptr<__nv_bfloat16>(), out.dim(0), static_cast<int>(out.dim(1)));
  MI_CUDA_CHECK_LAUNCH();
}

void pyramid_weighted_accum(const Tensor& src_bf16, float weight, const Tensor& accum_f32, bool first,
                            cudaStream_t stream) {
  require(src_bf16.device == Device::kCUDA && accum_f32.device == Device::kCUDA && src_bf16.dtype == DType::kBF16 &&
              accum_f32.dtype == DType::kF32 && src_bf16.is_contiguous() && accum_f32.is_contiguous() &&
              src_bf16.numel() == accum_f32.numel(),
          "pyramid_weighted_accum shape/dtype mismatch");
  const std::int64_t total = src_bf16.numel();
  if (total == 0) return;
  constexpr int kThreads = 256;
  pyramid_weighted_accum_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      src_bf16.ptr<__nv_bfloat16>(), weight, accum_f32.ptr<float>(), total, first);
  MI_CUDA_CHECK_LAUNCH();
}

void readout_add_role_emb(const Tensor& h, const Tensor& role_ids, const Tensor& role_emb, const Tensor& out,
                          cudaStream_t stream) {
  require(h.device == Device::kCUDA && role_ids.device == Device::kCUDA && role_emb.device == Device::kCUDA &&
              out.device == Device::kCUDA && h.dtype == DType::kBF16 && role_emb.dtype == DType::kBF16 &&
              out.dtype == DType::kBF16 && role_ids.dtype == DType::kI32 && h.rank == 2 && out.rank == 2 &&
              role_emb.rank == 2 && role_ids.rank == 1 && h.is_contiguous() && out.is_contiguous() &&
              role_emb.is_contiguous() && role_ids.is_contiguous() && h.dim(0) == out.dim(0) &&
              h.dim(1) == out.dim(1) && h.dim(0) == role_ids.dim(0) && role_emb.dim(0) == 11 &&
              role_emb.dim(1) == h.dim(1),
          "readout_add_role_emb shape/dtype mismatch");
  const std::int64_t total = h.numel();
  if (total == 0) return;
  constexpr int kThreads = 256;
  readout_add_role_emb_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      h.ptr<__nv_bfloat16>(), role_ids.ptr<int>(), role_emb.ptr<__nv_bfloat16>(), out.ptr<__nv_bfloat16>(), h.dim(0),
      static_cast<int>(h.dim(1)));
  MI_CUDA_CHECK_LAUNCH();
}

void readout_apply_role_prior(const Tensor& pred, const Tensor& role_ids, const Tensor& role_mean_f32,
                              const Tensor& role_scale_f32, const Tensor& out, cudaStream_t stream) {
  require(pred.device == Device::kCUDA && role_ids.device == Device::kCUDA && role_mean_f32.device == Device::kCUDA &&
              role_scale_f32.device == Device::kCUDA && out.device == Device::kCUDA && pred.dtype == DType::kBF16 &&
              out.dtype == DType::kBF16 && role_ids.dtype == DType::kI32 && role_mean_f32.dtype == DType::kF32 &&
              role_scale_f32.dtype == DType::kF32 && pred.rank == 2 && out.rank == 2 && role_ids.rank == 1 &&
              role_mean_f32.rank == 2 && pred.is_contiguous() && out.is_contiguous() && role_ids.is_contiguous() &&
              role_mean_f32.is_contiguous() && role_scale_f32.is_contiguous() && pred.dim(0) == out.dim(0) &&
              pred.dim(1) == out.dim(1) && pred.dim(0) == role_ids.dim(0) && role_mean_f32.dim(0) == 11 &&
              role_mean_f32.dim(1) == pred.dim(1) && role_scale_f32.numel() == 11,
          "readout_apply_role_prior shape/dtype mismatch");
  const std::int64_t total = pred.numel();
  if (total == 0) return;
  constexpr int kThreads = 256;
  readout_apply_role_prior_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      pred.ptr<__nv_bfloat16>(), role_ids.ptr<int>(), role_mean_f32.ptr<float>(), role_scale_f32.ptr<float>(),
      out.ptr<__nv_bfloat16>(), pred.dim(0), static_cast<int>(pred.dim(1)));
  MI_CUDA_CHECK_LAUNCH();
}

void add_residual_f32(const Tensor& x, const Tensor& delta_f32, const Tensor& out, bool broadcast,
                      cudaStream_t stream) {
  require(x.device == Device::kCUDA && delta_f32.device == Device::kCUDA && out.device == Device::kCUDA &&
              x.dtype == DType::kBF16 && out.dtype == DType::kBF16 && delta_f32.dtype == DType::kF32 &&
              x.rank == 2 && out.rank == 2 && x.is_contiguous() && out.is_contiguous() &&
              delta_f32.is_contiguous() && x.dim(0) == out.dim(0) && x.dim(1) == out.dim(1) &&
              (broadcast ? (delta_f32.numel() == x.dim(1)) : (delta_f32.numel() == x.numel())),
          "add_residual_f32 shape/dtype mismatch");
  const std::int64_t total = x.numel();
  if (total == 0) return;
  constexpr int kThreads = 256;
  add_residual_f32_kernel<<<static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      x.ptr<__nv_bfloat16>(), delta_f32.ptr<float>(), out.ptr<__nv_bfloat16>(), total,
      static_cast<int>(x.dim(1)), broadcast);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::qwen35_text::seft_kernels
