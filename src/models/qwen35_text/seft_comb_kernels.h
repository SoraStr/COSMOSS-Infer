// CUDA kernels for the native SEFT-COMB v8.2 (Qwen3.5-2B + Interleaved Anti-Causal Bridges +
// Full-Attn Pyramid Tap + Bidirectional Head + Role-Conditioned Readout) text encoder.
//
// Compatible with every compute capability supported by MossInfer (sm_70 through sm_120):
// no architecture-specific MMA or >48 KiB dynamic shared memory is required.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "core/tensor.h"

namespace mi::qwen35_text::seft_kernels {

// Standard 1-centered RMSNorm matching comb_encoder.RMSNorm:
//   out = bf16((x.float() * rsqrt(mean(x^2) + eps)) * weight.float())
// x and out are bf16 [..., D] with contiguous last dim (rank 2 or 3, arbitrary leading strides);
// weight is contiguous f32 [D] or bf16 [D]. out may alias x.
void rms_norm_1c(const Tensor& x, const Tensor& weight, const Tensor& out, cudaStream_t stream, float eps = 1e-6f);

// Builds 1D RoPE half-dim sin/cos tables for positions 0..max_len-1 with frequency base (10000.0):
//   sin_half, cos_half: contiguous f32 [max_len, head_dim / 2].
void rope_1d_table(const Tensor& sin_half, const Tensor& cos_half, float base, cudaStream_t stream);

// Applies 1D half-split RoPE per varlen sequence (restarting at position 0 per sequence in cu_seqlens):
//   x, out: bf16 [T, H, D] (D even, contiguous last dim; arbitrary dim-0/dim-1 strides); out may alias x.
//   sin_half, cos_half: contiguous f32 [max_len, D / 2]. cu_seqlens: contiguous i32 [N + 1].
void rope_1d_apply(const Tensor& x, const Tensor& sin_half, const Tensor& cos_half, const Tensor& cu_seqlens,
                   const Tensor& out, cudaStream_t stream);

// Exact fp32-softmax varlen SDPA for head_dim = 128 (anti-causal inclusive j >= i for interleaved bridges,
// or full unmasked bidirectional attention).
//   q, k, v, out: bf16 [T, H, 128] (contiguous last dim; arbitrary dim-0/dim-1 strides).
//   cu_seqlens: contiguous i32 [N + 1].
void sdpa_varlen_hdim128(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                         const Tensor& cu_seqlens, bool anti_causal, float scale, cudaStream_t stream);

// out[t, c] = bf16(x[t, c] + tanh(gate[c]) * y[t, c]).
// x, y, out: contiguous bf16 [T, C] (out may alias x); gate: contiguous f32 [C].
void gated_tanh_residual_add(const Tensor& x, const Tensor& y, const Tensor& gate_f32, const Tensor& out,
                             cudaStream_t stream);

// Splits contiguous bf16 gate_up [T, 2*H] along the last dim into [gate | up] and computes
//   out[t, c] = bf16(silu(gate) * up), contiguous bf16 [T, H].
void silu_mul_split2(const Tensor& gate_up, const Tensor& out, cudaStream_t stream);

// Accumulates a weighted pyramid tap into fp32 accumulator:
//   accum[i] = first ? (weight * float(src[i])) : (accum[i] + weight * float(src[i])).
void pyramid_weighted_accum(const Tensor& src_bf16, float weight, const Tensor& accum_f32, bool first,
                            cudaStream_t stream);

// Readout input preparation: out[t, c] = bf16(h[t, c] + role_emb[role_ids[t], c]).
// h, out: contiguous bf16 [T, D]; role_ids: contiguous i32 [T] in [0, 10]; role_emb: contiguous bf16 [11, D].
void readout_add_role_emb(const Tensor& h, const Tensor& role_ids, const Tensor& role_emb, const Tensor& out,
                          cudaStream_t stream);

// Readout role prior projection: out[t, c] = bf16(role_mean[r, c] + pred[t, c] * role_scale[r]), r = role_ids[t].
// pred, out: contiguous bf16 [T, out_dim]; role_ids: contiguous i32 [T];
// role_mean: contiguous f32 [11, out_dim]; role_scale: contiguous f32 [11].
void readout_apply_role_prior(const Tensor& pred, const Tensor& role_ids, const Tensor& role_mean_f32,
                              const Tensor& role_scale_f32, const Tensor& out, cudaStream_t stream);

// Concept Cartridge residual injection:
//   out[t, c] = bf16(float(x[t, c]) + delta[(broadcast ? 0 : t * C) + c]).
// x, out: contiguous bf16 [T, C] (out may alias x); delta_f32: contiguous f32 [C] (broadcast) or [T, C].
void add_residual_f32(const Tensor& x, const Tensor& delta_f32, const Tensor& out, bool broadcast,
                      cudaStream_t stream);

}  // namespace mi::qwen35_text::seft_kernels
