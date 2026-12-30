// Native C++20/CUDA execution engine for SEFT-COMB v8.2 text encoders (see seft_comb_encoder.h).
#include "models/qwen35_text/seft_comb_encoder.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "kernels/attention/flash_attention.h"
#include "kernels/basic/elementwise.h"
#include "kernels/basic/gemm.h"
#include "kernels/basic/norm.h"
#include "kernels/basic/rope.h"
#include "kernels/gdn/gdn.h"
#include "kernels/quant/quant.h"
#include "kernels/quant/w4a8_decode.h"
#include "kernels/sm75/sm75.h"
#include "models/qwen35_text/seft_comb_kernels.h"
#include "models/qwen35_text/text_encoder.h"
#include "runtime/device_arena.h"
#include "util/xxh64.h"
#include "weights/file_reader.h"
#include "weights/quant/quant_codec.h"

namespace mi::qwen35_text {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("seft_comb: " + msg); }

DType to_core_dtype(weights::DType d) {
  switch (d) {
    case weights::DType::kBF16: return DType::kBF16;
    case weights::DType::kF16: return DType::kF16;
    case weights::DType::kF32: return DType::kF32;
    case weights::DType::kI8: return DType::kI8;
    case weights::DType::kU8: return DType::kU8;
    case weights::DType::kF8E4M3: return DType::kU8;
    case weights::DType::kI32: return DType::kI32;
    default: fail(std::string("unsupported tensor dtype ") + weights::dtype_name(d));
  }
}

Tensor strided_view(void* data, DType dtype, std::initializer_list<std::int64_t> shape,
                    std::initializer_list<std::int64_t> stride) {
  Tensor t = Tensor::view(data, dtype, Device::kCUDA, shape);
  std::size_t i = 0;
  for (auto s : stride) t.stride[i++] = s;
  return t;
}

// IEEE-754 binary16 -> binary32 (host CPU for INT8-quantized embed_tokens gather).
float fp16_to_float(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return (h & 0x8000u) ? -v : v;
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(f);
}

void convert_linears_f16(std::map<std::string, Tensor, std::less<>>& w, cudaStream_t stream) {
  if (!kernels::sm75::fp16_weights()) return;
  for (auto& [name, t] : w) {
    if (t.rank == 2 && (t.dtype == DType::kBF16 || t.dtype == DType::kF16) && name != "readout.role_emb.weight") {
      kernels::sm75::convert_weight_storage_inplace(t, stream);
    }
  }
}

struct Batch {
  std::vector<std::int64_t> cu;
  Tensor cu_dev;
  std::int64_t tokens = 0;
  int max_len = 0;
  Tensor qwen_rope;    // bf16 [max_len, 64]
  Tensor head_sin;     // f32 [max_len, 64]
  Tensor head_cos;     // f32 [max_len, 64]

  template <typename F>
  void for_each_sequence(F&& f) const {
    for (std::size_t i = 0; i + 1 < cu.size(); ++i) f(cu[i], cu[i + 1]);
  }
};

std::size_t quant_scratch_bytes(const SeftCombModel& model, std::int64_t t) {
  using runtime::align_up;
  std::size_t total = 0;
  const SeftCombConfig& c = model.config();
  const std::int64_t max_k = std::max<std::int64_t>({c.intermediate_size, c.bidir_mlp_dim, c.readout_hidden, c.dim});
  if (model.precision() != Precision::kBF16) {
    total += align_up(static_cast<std::size_t>(t * max_k)) + align_up(static_cast<std::size_t>(t) * sizeof(float));
  }
  if (model.max_grouped_elems() > 0) {
    total += align_up(static_cast<std::size_t>(model.max_grouped_elems())) + align_up(sizeof(unsigned));
  }
  return total;
}

}  // namespace

std::uint64_t seft_comb_numerics_id(Precision precision) {
  const std::uint64_t code = precision == Precision::kBF16 ? 1 : precision == Precision::kInt8 ? 2 : 3;
  int device = 0, major = 0, minor = 0;
  MI_CUDA_CHECK(cudaGetDevice(&device));
  MI_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  MI_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  const std::uint64_t int8_v = precision == Precision::kBF16 ? 0 : kernels::quant::kInt8NumericsVersion;
  const std::uint64_t dec_v = precision == Precision::kW4A8 ? kernels::quant::kGroupedDecodeVersion : 0;
  const std::uint64_t fields[] = {0x53454654434F4D42ULL, kSeftCombNumericsVersion, code,
                                  static_cast<std::uint64_t>(major * 10 + minor),
                                  static_cast<std::uint64_t>(cublasLtGetVersion()), int8_v, dec_v};
  return xxh64(fields, sizeof(fields));
}

struct SeftCombEncoder::Impl {
  const SeftCombModel& model;
  const SeftCombConfig& cfg;
  runtime::DeviceArena& arena;
  cudaStream_t stream;
  weights::MappedFile mapped;
  kernels::Gemm gemm;

  // Per-encode transient state
  void* gemm_ws = nullptr;
  std::int8_t* xq = nullptr;
  float* xs = nullptr;
  const void* xq_src = nullptr;
  std::int64_t xq_k = 0;
  std::int8_t* decode_buf = nullptr;
  unsigned* invalid = nullptr;

  Impl(const SeftCombModel& m, runtime::DeviceArena& a, cudaStream_t s)
      : model(m), cfg(m.config()), arena(a), stream(s), mapped(m.path()) {}

  std::map<std::string, Tensor, std::less<>> upload_bucket(const std::vector<const weights::TensorInfo*>& bucket,
                                                           void* buf, std::size_t buf_bytes) {
    mapped.check_unchanged(model.safetensors().file_size());
    std::map<std::string, Tensor, std::less<>> out;
    auto* cur = static_cast<std::byte*>(buf);
    std::size_t used = 0;
    for (const weights::TensorInfo* t : bucket) {
      const std::size_t nbytes = static_cast<std::size_t>(t->nbytes);
      const std::size_t aligned = runtime::align_up(nbytes);
      if (used + aligned > buf_bytes) fail("internal: weight buffer overflow uploading " + t->name);
      MI_CUDA_CHECK(cudaMemcpyAsync(cur, mapped.data() + t->offset, nbytes, cudaMemcpyHostToDevice, stream));
      out.emplace(t->name,
                  Tensor::view(cur, to_core_dtype(t->dtype), Device::kCUDA, t->shape.data(), static_cast<int>(t->shape.size())));
      cur += aligned;
      used += aligned;
    }
    MI_CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
  }

  void linear_bf16(const Batch& b, const Tensor& out, const Tensor& x, const Tensor& w, const Tensor* bias) {
    b.for_each_sequence([&](std::int64_t s, std::int64_t e) {
      gemm.linear(out.slice0(s, e), x.slice0(s, e), w, bias, gemm_ws, kernels::Gemm::kWorkspaceBytes, stream);
    });
  }

  void quantize_input(const Batch& b, const Tensor& x) {
    if (model.precision() == Precision::kBF16) return;
    if (xq_src == x.data && xq_k == x.dim(1)) return;
    kernels::quant::rotate_quantize(x.ptr<__nv_bfloat16>(), x.stride[0], xq, x.dim(1), xs, b.tokens,
                                    static_cast<int>(x.dim(1)), stream);
    xq_src = x.data;
    xq_k = x.dim(1);
  }

  void lin(const Batch& b, const Tensor& out, const Tensor& x, const std::map<std::string, Tensor, std::less<>>& w,
           const std::string& module, const std::string& bias_name = {}) {
    const SeftLinearDesc* desc = model.find_linear(module);
    if (desc == nullptr) fail("internal: unknown linear " + module);
    const Tensor* bias_t = bias_name.empty() ? nullptr : &w.at(bias_name);
    if (desc->info.kind == LinearInfo::Kind::kBF16) {
      linear_bf16(b, out, x, w.at(module + ".weight"), bias_t);
      return;
    }
    quantize_input(b, x);
    kernels::quant::Int8Operands op;
    op.x_q = xq;
    op.ldx = xq_k;
    op.x_scale = xs;
    op.m = b.tokens;
    op.n = desc->info.n;
    op.k = desc->info.k;
    if (desc->info.kind == LinearInfo::Kind::kInt8) {
      op.w = w.at(module + ".weight").ptr<std::int8_t>();
      op.w_scale = w.at(module + ".weight_scale").ptr<float>();
    } else {
      kernels::quant::GroupedCodes gc;
      gc.packed = static_cast<const std::uint8_t*>(w.at(module + ".weight").data);
      gc.s_rel = static_cast<const std::uint8_t*>(w.at(module + ".weight_s_rel").data);
      gc.codebook = desc->info.codebook ? w.at(module + ".weight_codebook").ptr<float>() : nullptr;
      gc.n = desc->info.n;
      gc.k = desc->info.k;
      gc.bits = desc->info.bits;
      gc.group = desc->info.group;
      kernels::quant::decode_grouped_int8(gc, decode_buf, invalid, stream);
      op.w = decode_buf;
      op.w_scale = w.at(module + ".weight_s_channel").ptr<float>();
    }
    const __nv_bfloat16* bias_ptr = bias_t != nullptr ? bias_t->ptr<__nv_bfloat16>() : nullptr;
    kernels::quant::int8_gemm(op, bias_ptr, out.ptr<__nv_bfloat16>(), out.stride[0], stream);
  }

  void norm_qwen(const Batch& b, const Tensor& x, const Tensor& w, const Tensor& out) {
    b.for_each_sequence([&](std::int64_t s, std::int64_t e) {
      kernels::rms_norm_qwen(x.slice0(s, e), w, out.slice0(s, e), stream);
    });
  }

  void gather_embeddings(const std::vector<std::vector<std::int32_t>>& seqs, const Tensor& x) {
    mapped.check_unchanged(model.safetensors().file_size());
    const std::size_t d = static_cast<std::size_t>(cfg.dim);
    std::vector<std::uint16_t> host(static_cast<std::size_t>(x.dim(0)) * d);
    const weights::TensorInfo& emb = model.require_tensor("backbone.embed_tokens.weight");

    if (cfg.embed_bits == 16) {
      const std::byte* base = mapped.data() + emb.offset;
      const std::size_t row_bytes = d * sizeof(std::uint16_t);
      std::size_t row = 0;
      for (const auto& s : seqs) {
        for (std::int32_t id : s) {
          std::memcpy(host.data() + row++ * d, base + static_cast<std::size_t>(id) * row_bytes, row_bytes);
        }
      }
    } else {
      const weights::TensorInfo& sc = model.require_tensor("backbone.embed_tokens.scales");
      const auto* q_base = reinterpret_cast<const std::int8_t*>(mapped.data() + emb.offset);
      const std::size_t ng = d / static_cast<std::size_t>(cfg.embed_group_size);
      const std::size_t gs = static_cast<std::size_t>(cfg.embed_group_size);
      const bool sc_f16 = sc.dtype == weights::DType::kF16;
      const auto* s16_base = reinterpret_cast<const std::uint16_t*>(mapped.data() + sc.offset);
      const auto* s32_base = reinterpret_cast<const float*>(mapped.data() + sc.offset);
      std::size_t row = 0;
      for (const auto& s : seqs) {
        for (std::int32_t id : s) {
          const std::int8_t* qr = q_base + static_cast<std::size_t>(id) * d;
          std::uint16_t* dst = host.data() + row++ * d;
          for (std::size_t g = 0; g < ng; ++g) {
            const float scale = sc_f16 ? fp16_to_float(s16_base[static_cast<std::size_t>(id) * ng + g])
                                       : s32_base[static_cast<std::size_t>(id) * ng + g];
            for (std::size_t j = 0; j < gs; ++j) {
              dst[g * gs + j] = quant::float_to_bf16(static_cast<float>(qr[g * gs + j]) * scale);
            }
          }
        }
      }
    }
    MI_CUDA_CHECK(cudaMemcpyAsync(x.data, host.data(), host.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
    MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  void run_full_attention(const std::string& p, const std::map<std::string, Tensor, std::less<>>& w, const Batch& b,
                          const Tensor& h, const Tensor& y) {
    const std::int64_t t = b.tokens;
    const std::int64_t qg_dim = cfg.full_qg_dim();
    const std::int64_t kv_dim = cfg.full_kv_dim();
    const std::int64_t hd = cfg.head_dim;
    const std::int64_t nh = cfg.num_heads;
    const std::int64_t nkv = cfg.num_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    runtime::StackScope scope(arena);
    Tensor qg = arena.alloc_tensor(DType::kBF16, {t, qg_dim});
    Tensor k = arena.alloc_tensor(DType::kBF16, {t, kv_dim});
    Tensor v = arena.alloc_tensor(DType::kBF16, {t, kv_dim});
    lin(b, qg, h, w, p + "self_attn.q_proj");
    lin(b, k, h, w, p + "self_attn.k_proj");
    lin(b, v, h, w, p + "self_attn.v_proj");
    xq_src = nullptr;

    Tensor q_raw = strided_view(qg.data, DType::kBF16, {t, nh, hd}, {qg_dim, 2 * hd, 1});
    Tensor gate = strided_view(qg.ptr<std::uint16_t>() + hd, DType::kBF16, {t, nh, hd}, {qg_dim, 2 * hd, 1});
    Tensor q = arena.alloc_tensor(DType::kBF16, {t, nh, hd});
    Tensor k3 = k.reshaped({t, nkv, hd});
    Tensor v3 = v.reshaped({t, nkv, hd});
    const Tensor& q_norm = w.at(p + "self_attn.q_norm.weight");
    const Tensor& k_norm = w.at(p + "self_attn.k_norm.weight");
    b.for_each_sequence([&](std::int64_t s, std::int64_t e) {
      const Tensor table = b.qwen_rope.slice0(0, e - s);
      kernels::rms_norm_qwen(q_raw.slice0(s, e), q_norm, q.slice0(s, e), stream);
      kernels::rms_norm_qwen(k3.slice0(s, e), k_norm, k3.slice0(s, e), stream);
      kernels::qwen_rope_apply(q.slice0(s, e), table, q.slice0(s, e), stream);
      kernels::qwen_rope_apply(k3.slice0(s, e), table, k3.slice0(s, e), stream);
    });

    Tensor attn = arena.alloc_tensor(DType::kBF16, {t, nh, hd});
    const std::size_t ws_bytes = attention::flash_fwd_workspace_bytes(t, static_cast<int>(nh));
    void* ws = arena.alloc_stack(ws_bytes);
    attention::flash_fwd(q, k3, v3, attn, b.cu_dev, b.cu_dev, b.max_len, /*causal=*/true, attn_scale, ws, ws_bytes,
                         stream);
    kernels::sigmoid_mul(attn, gate, attn, stream);
    const Tensor attn2 = attn.reshaped({t, nh * hd});
    lin(b, y, attn2, w, p + "self_attn.o_proj");
    xq_src = nullptr;
  }

  void run_gdn(const std::string& p, const std::map<std::string, Tensor, std::less<>>& w, const Batch& b,
               const Tensor& h, const Tensor& y) {
    const std::int64_t t = b.tokens;
    const int nk = cfg.linear_num_k_heads;
    const int nv = cfg.linear_num_v_heads;
    const int hd = cfg.linear_head_dim;
    const int conv_dim = cfg.gdn_conv_dim();
    const int val_dim = cfg.gdn_value_dim();

    runtime::StackScope scope(arena);
    Tensor qkv = arena.alloc_tensor(DType::kBF16, {t, conv_dim});
    Tensor z = arena.alloc_tensor(DType::kBF16, {t, val_dim});
    Tensor bb = arena.alloc_tensor(DType::kBF16, {t, nv});
    Tensor aa = arena.alloc_tensor(DType::kBF16, {t, nv});
    lin(b, qkv, h, w, p + "linear_attn.in_proj_qkv");
    lin(b, z, h, w, p + "linear_attn.in_proj_z");
    lin(b, bb, h, w, p + "linear_attn.in_proj_b");
    lin(b, aa, h, w, p + "linear_attn.in_proj_a");
    xq_src = nullptr;

    Tensor conv = arena.alloc_tensor(DType::kBF16, {t, conv_dim});
    gdn::causal_conv1d_silu(qkv, w.at(p + "linear_attn.conv1d.weight").reshaped({conv_dim, cfg.conv_kernel}), b.cu_dev,
                            conv, conv_dim, stream);
    Tensor g = arena.alloc_tensor(DType::kF32, {t, nv});
    Tensor beta = arena.alloc_tensor(DType::kBF16, {t, nv});
    gdn::gates(aa, bb, w.at(p + "linear_attn.A_log"), w.at(p + "linear_attn.dt_bias"), g, beta, nv, stream);

    Tensor core = arena.alloc_tensor(DType::kBF16, {t, nv, hd});
    const std::size_t ws_bytes = gdn::chunk_gated_delta_rule_workspace_bytes(t, nv);
    void* ws = arena.alloc_stack(ws_bytes);
    gdn::chunk_gated_delta_rule(conv, g, beta, b.cu_dev, b.max_len, core, nullptr, ws, ws_bytes, nk, nv, stream);

    const Tensor z3 = z.reshaped({t, nv, hd});
    const Tensor& norm_w = w.at(p + "linear_attn.norm.weight");
    b.for_each_sequence([&](std::int64_t s, std::int64_t e) {
      kernels::rms_norm_gated_qwen(core.slice0(s, e), z3.slice0(s, e), norm_w, core.slice0(s, e), stream);
    });
    const Tensor core2 = core.reshaped({t, val_dim});
    lin(b, y, core2, w, p + "linear_attn.out_proj");
    xq_src = nullptr;
  }

  void run_backbone_layer(int layer_idx, const std::map<std::string, Tensor, std::less<>>& w, const Batch& b,
                          const Tensor& x, const Tensor& h, const Tensor& y) {
    const std::string p = "backbone.layers." + std::to_string(layer_idx) + ".";
    norm_qwen(b, x, w.at(p + "input_layernorm.weight"), h);
    if (layer_idx % 4 == 3) {
      run_full_attention(p, w, b, h, y);
    } else {
      run_gdn(p, w, b, h, y);
    }
    kernels::residual_add(x, y, x, stream);
    xq_src = nullptr;

    norm_qwen(b, x, w.at(p + "post_attention_layernorm.weight"), h);
    {
      runtime::StackScope scope(arena);
      Tensor gate = arena.alloc_tensor(DType::kBF16, {b.tokens, cfg.intermediate_size});
      Tensor up = arena.alloc_tensor(DType::kBF16, {b.tokens, cfg.intermediate_size});
      lin(b, gate, h, w, p + "mlp.gate_proj");
      lin(b, up, h, w, p + "mlp.up_proj");
      xq_src = nullptr;
      kernels::silu_mul(gate, up, gate, stream);
      lin(b, y, gate, w, p + "mlp.down_proj");
      xq_src = nullptr;
    }
    kernels::residual_add(x, y, x, stream);
    xq_src = nullptr;
  }

  // ZeroInitAntiCausalBridge (inclusive upper-triangular j >= i, bridge_dim=1024, heads=8, head_dim=128)
  void run_anti_causal_bridge(int layer_idx, const std::map<std::string, Tensor, std::less<>>& w, const Batch& b,
                              const Tensor& x, const Tensor& h, const Tensor& y) {
    const std::string bp = "interleaved_bridges." + std::to_string(layer_idx) + ".";
    const std::int64_t t = b.tokens;
    const std::int64_t bdim = cfg.bridge_dim;
    const std::int64_t bh = cfg.bridge_heads;
    const std::int64_t bhd = bdim / bh;  // 128
    const float scale = 1.0f / std::sqrt(static_cast<float>(bhd));

    seft_kernels::rms_norm_1c(x, w.at(bp + "norm.weight"), h, stream);
    {
      runtime::StackScope scope(arena);
      Tensor qkv = arena.alloc_tensor(DType::kBF16, {t, 3 * bdim});
      lin(b, qkv, h, w, bp + "qkv");
      xq_src = nullptr;
      Tensor q = strided_view(qkv.data, DType::kBF16, {t, bh, bhd}, {3 * bdim, bhd, 1});
      Tensor k = strided_view(qkv.ptr<std::uint16_t>() + bdim, DType::kBF16, {t, bh, bhd}, {3 * bdim, bhd, 1});
      Tensor v = strided_view(qkv.ptr<std::uint16_t>() + 2 * bdim, DType::kBF16, {t, bh, bhd}, {3 * bdim, bhd, 1});
      seft_kernels::rms_norm_1c(q, w.at(bp + "q_norm.weight"), q, stream);
      seft_kernels::rms_norm_1c(k, w.at(bp + "k_norm.weight"), k, stream);
      seft_kernels::rope_1d_apply(q, b.head_sin, b.head_cos, b.cu_dev, q, stream);
      seft_kernels::rope_1d_apply(k, b.head_sin, b.head_cos, b.cu_dev, k, stream);
      Tensor attn = arena.alloc_tensor(DType::kBF16, {t, bh, bhd});
      seft_kernels::sdpa_varlen_hdim128(q, k, v, attn, b.cu_dev, /*anti_causal=*/true, scale, stream);
      const Tensor attn2 = attn.reshaped({t, bdim});
      lin(b, y, attn2, w, bp + "o_proj");
      xq_src = nullptr;
    }
    kernels::residual_add(x, y, x, stream);
    xq_src = nullptr;
  }

  // ZeroInitResidualBidirBlock (full bidirectional attention, dim=2048, heads=16, head_dim=128, mlp=5120)
  void run_bidir_block(int blk_idx, const std::map<std::string, Tensor, std::less<>>& w, const Batch& b,
                       const Tensor& x, const Tensor& h, const Tensor& y) {
    const std::string hp = "head_blocks." + std::to_string(blk_idx) + ".";
    const std::int64_t t = b.tokens;
    const std::int64_t dim = cfg.dim;
    const std::int64_t nh = cfg.bidir_heads;
    const std::int64_t hd = dim / nh;  // 128
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    seft_kernels::rms_norm_1c(x, w.at(hp + "norm1.weight"), h, stream);
    {
      runtime::StackScope scope(arena);
      Tensor qkv = arena.alloc_tensor(DType::kBF16, {t, 3 * dim});
      lin(b, qkv, h, w, hp + "qkv");
      xq_src = nullptr;
      Tensor q = strided_view(qkv.data, DType::kBF16, {t, nh, hd}, {3 * dim, hd, 1});
      Tensor k = strided_view(qkv.ptr<std::uint16_t>() + dim, DType::kBF16, {t, nh, hd}, {3 * dim, hd, 1});
      Tensor v = strided_view(qkv.ptr<std::uint16_t>() + 2 * dim, DType::kBF16, {t, nh, hd}, {3 * dim, hd, 1});
      seft_kernels::rms_norm_1c(q, w.at(hp + "q_norm.weight"), q, stream);
      seft_kernels::rms_norm_1c(k, w.at(hp + "k_norm.weight"), k, stream);
      seft_kernels::rope_1d_apply(q, b.head_sin, b.head_cos, b.cu_dev, q, stream);
      seft_kernels::rope_1d_apply(k, b.head_sin, b.head_cos, b.cu_dev, k, stream);
      Tensor attn = arena.alloc_tensor(DType::kBF16, {t, nh, hd});
      const std::size_t ws_bytes = attention::flash_fwd_workspace_bytes(t, static_cast<int>(nh));
      void* ws = arena.alloc_stack(ws_bytes);
      attention::flash_fwd(q, k, v, attn, b.cu_dev, b.cu_dev, b.max_len, /*causal=*/false, scale, ws, ws_bytes, stream);
      const Tensor attn2 = attn.reshaped({t, dim});
      lin(b, y, attn2, w, hp + "o_proj");
      xq_src = nullptr;
    }
    seft_kernels::gated_tanh_residual_add(x, y, w.at(hp + "attn_gate"), x, stream);
    xq_src = nullptr;

    seft_kernels::rms_norm_1c(x, w.at(hp + "norm2.weight"), h, stream);
    {
      runtime::StackScope scope(arena);
      Tensor gu = arena.alloc_tensor(DType::kBF16, {t, 2 * cfg.bidir_mlp_dim});
      Tensor act = arena.alloc_tensor(DType::kBF16, {t, cfg.bidir_mlp_dim});
      lin(b, gu, h, w, hp + "ffn.gate_up");
      xq_src = nullptr;
      seft_kernels::silu_mul_split2(gu, act, stream);
      lin(b, y, act, w, hp + "ffn.down");
      xq_src = nullptr;
    }
    seft_kernels::gated_tanh_residual_add(x, y, w.at(hp + "ffn_gate"), x, stream);
    xq_src = nullptr;
  }
};

SeftCombEncoder::SeftCombEncoder(const SeftCombModel& model, runtime::DeviceArena& arena, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(model, arena, stream)) {}

SeftCombEncoder::~SeftCombEncoder() = default;

std::size_t SeftCombEncoder::workspace_bytes(const SeftCombModel& model, std::span<const std::int64_t> lengths) {
  using runtime::align_up;
  const SeftCombConfig& c = model.config();
  std::int64_t t = 0, max_len = 0;
  for (std::int64_t s : lengths) {
    t += s;
    max_len = std::max(max_len, s);
  }
  const auto rows = [&](std::int64_t cols, std::size_t elem) {
    return align_up(static_cast<std::size_t>(t * cols) * elem);
  };
  const std::size_t weight_buf = align_up(std::max(model.max_layer_bytes(), model.head_bytes()));
  const std::size_t fixed =
      rows(c.out_dim, 2) +                                           // output [T, 4096]
      weight_buf +                                                   // single reused layer / head weight buffer
      align_up(kernels::Gemm::kWorkspaceBytes) +                     // cuBLASLt workspace
      align_up((lengths.size() + 1) * sizeof(std::int32_t)) +        // cu_seqlens
      align_up(static_cast<std::size_t>(t) * sizeof(std::int32_t)) + // role_ids
      align_up(static_cast<std::size_t>(max_len * kernels::kQwenRopeDim) * 2) +
      2 * align_up(static_cast<std::size_t>(max_len * 64) * sizeof(float)) +  // head sin/cos
      3 * rows(c.dim, 2) +                                           // x, h, y
      static_cast<std::size_t>(c.pyramid_taps.size()) * rows(c.dim, 2) +  // saved pyramid taps
      quant_scratch_bytes(model, t);

  const std::size_t full_attn =
      rows(c.full_qg_dim(), 2) + 2 * rows(c.full_kv_dim(), 2) + 2 * rows(c.num_heads * c.head_dim, 2) +
      align_up(attention::flash_fwd_workspace_bytes(t, c.num_heads));
  const std::size_t gdn_ws =
      2 * rows(c.gdn_conv_dim(), 2) + rows(c.gdn_value_dim(), 2) + 3 * rows(c.linear_num_v_heads, 2) +
      rows(c.linear_num_v_heads, 4) + rows(c.gdn_value_dim(), 2) +
      align_up(gdn::chunk_gated_delta_rule_workspace_bytes(t, c.linear_num_v_heads));
  const std::size_t mlp_ws = 2 * rows(c.intermediate_size, 2);
  const std::size_t bridge_ws = rows(3 * c.bridge_dim, 2) + rows(c.bridge_dim, 2);
  const std::size_t pyramid_ws = rows(c.dim, 4);
  const std::size_t bidir_attn =
      rows(3 * c.dim, 2) + rows(c.dim, 2) + align_up(attention::flash_fwd_workspace_bytes(t, c.bidir_heads));
  const std::size_t bidir_ffn = rows(2 * c.bidir_mlp_dim, 2) + rows(c.bidir_mlp_dim, 2);
  const std::size_t readout_ws = rows(2 * c.readout_hidden, 2) + rows(c.readout_hidden, 2) + rows(c.out_dim, 2);
  const std::size_t cartridge_broadcast_ws = align_up(static_cast<std::size_t>(c.out_dim) * sizeof(float));

  return fixed + cartridge_broadcast_ws +
         std::max({full_attn, gdn_ws, mlp_ws, bridge_ws, pyramid_ws, bidir_attn, bidir_ffn, readout_ws});
}

std::vector<std::vector<std::uint16_t>> SeftCombEncoder::encode_to_host(
    const std::vector<std::vector<std::int32_t>>& sequences, const std::atomic<bool>* cancel,
    const ComposedCartridges* cartridges) {
  Impl& m = *impl_;
  const SeftCombConfig& c = m.cfg;
  if (sequences.empty()) throw std::invalid_argument("seft_comb::encode: no sequences");
  Batch b;
  b.cu.push_back(0);
  for (const auto& s : sequences) {
    const std::int64_t slen = static_cast<std::int64_t>(s.size());
    if (slen < 10) {
      throw std::invalid_argument("seft_comb::encode: MOSS prompt must have >= 10 tokens, got " +
                                  std::to_string(slen));
    }
    if (cartridges != nullptr && cartridges->mid_seq_len > 0 && slen != cartridges->mid_seq_len) {
      throw std::invalid_argument("seft_comb cartridge: concept_mid sequence length " +
                                  std::to_string(cartridges->mid_seq_len) + " does not match prompt length " +
                                  std::to_string(slen));
    }
    if (cartridges != nullptr && cartridges->out_seq_len > 0 && slen != cartridges->out_seq_len) {
      throw std::invalid_argument("seft_comb cartridge: concept_out sequence length " +
                                  std::to_string(cartridges->out_seq_len) + " does not match prompt length " +
                                  std::to_string(slen));
    }
    for (std::int32_t id : s) {
      if (id < 0 || id >= c.vocab_size) {
        throw std::invalid_argument("seft_comb::encode: token id " + std::to_string(id) + " outside vocabulary");
      }
    }
    b.cu.push_back(b.cu.back() + slen);
    b.max_len = std::max(b.max_len, static_cast<int>(slen));
  }
  b.tokens = b.cu.back();
  const std::vector<std::int64_t> out_cu =
      (cartridges != nullptr && cartridges->total_tokens > 0) ? expand_cu_seqlens(b.cu, cartridges->total_tokens) : b.cu;
  const std::vector<std::int32_t> roles_host = build_moss_role_ids(b.cu);

  last_load_s_ = 0.0;
  last_compute_s_ = 0.0;
  runtime::StackScope whole_call(m.arena);
  Tensor out_dev = m.arena.alloc_tensor(DType::kBF16, {b.tokens, c.out_dim});
  const std::size_t weight_buf_bytes = runtime::align_up(std::max(m.model.max_layer_bytes(), m.model.head_bytes()));
  void* weight_buf = m.arena.alloc_stack(weight_buf_bytes);
  m.gemm_ws = m.arena.alloc_stack(kernels::Gemm::kWorkspaceBytes);

  b.cu_dev = m.arena.alloc_tensor(DType::kI32, {static_cast<std::int64_t>(b.cu.size())});
  std::vector<std::int32_t> cu32(b.cu.begin(), b.cu.end());
  MI_CUDA_CHECK(cudaMemcpyAsync(b.cu_dev.data, cu32.data(), cu32.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                m.stream));
  Tensor role_ids_dev = m.arena.alloc_tensor(DType::kI32, {b.tokens});
  MI_CUDA_CHECK(cudaMemcpyAsync(role_ids_dev.data, roles_host.data(), roles_host.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice, m.stream));

  b.qwen_rope = m.arena.alloc_tensor(DType::kBF16, {b.max_len, kernels::kQwenRopeDim});
  kernels::qwen_rope_table(b.qwen_rope, m.stream);
  b.head_sin = m.arena.alloc_tensor(DType::kF32, {b.max_len, 64});
  b.head_cos = m.arena.alloc_tensor(DType::kF32, {b.max_len, 64});
  seft_kernels::rope_1d_table(b.head_sin, b.head_cos, 10000.0f, m.stream);

  Tensor x = m.arena.alloc_tensor(DType::kBF16, {b.tokens, c.dim});
  Tensor h = m.arena.alloc_tensor(DType::kBF16, {b.tokens, c.dim});
  Tensor y = m.arena.alloc_tensor(DType::kBF16, {b.tokens, c.dim});

  std::vector<Tensor> saved_taps;
  saved_taps.reserve(c.pyramid_taps.size());
  for (std::size_t k = 0; k < c.pyramid_taps.size(); ++k) {
    saved_taps.push_back(m.arena.alloc_tensor(DType::kBF16, {b.tokens, c.dim}));
  }

  // Quantization scratch
  const std::int64_t max_k = std::max<std::int64_t>({c.intermediate_size, c.bidir_mlp_dim, c.readout_hidden, c.dim});
  if (m.model.precision() != Precision::kBF16) {
    m.xq = static_cast<std::int8_t*>(m.arena.alloc_stack(static_cast<std::size_t>(b.tokens * max_k)));
    m.xs = static_cast<float*>(m.arena.alloc_stack(static_cast<std::size_t>(b.tokens) * sizeof(float)));
  }
  if (m.model.max_grouped_elems() > 0) {
    m.decode_buf = static_cast<std::int8_t*>(m.arena.alloc_stack(static_cast<std::size_t>(m.model.max_grouped_elems())));
    m.invalid = static_cast<unsigned*>(m.arena.alloc_stack(sizeof(unsigned)));
    MI_CUDA_CHECK(cudaMemsetAsync(m.invalid, 0, sizeof(unsigned), m.stream));
  }

  struct Cleanup {
    Impl& m;
    ~Cleanup() {
      m.gemm_ws = nullptr;
      m.xq = nullptr;
      m.xs = nullptr;
      m.xq_src = nullptr;
      m.xq_k = 0;
      m.decode_buf = nullptr;
      m.invalid = nullptr;
    }
  } cleanup{m};

  auto t0 = Clock::now();
  m.gather_embeddings(sequences, x);
  last_load_s_ += seconds_since(t0);

  // Map pyramid tap layer index -> saved_taps slot
  std::map<int, std::size_t> tap_slot;
  for (std::size_t k = 0; k < c.pyramid_taps.size(); ++k) tap_slot[c.pyramid_taps[k]] = k;
  const auto has_bridge = [&](int layer_idx) {
    return std::find(c.interleaved_layers.begin(), c.interleaved_layers.end(), layer_idx) != c.interleaved_layers.end();
  };

  // 1. Run 24 backbone layers (+ interleaved anti-causal bridges + pyramid tap captures)
  for (int i = 0; i < c.num_layers; ++i) {
    if (cancel != nullptr && cancel->load()) throw Cancelled();
    t0 = Clock::now();
    auto w = m.upload_bucket(m.model.layer_tensors(i), weight_buf, weight_buf_bytes);
    last_load_s_ += seconds_since(t0);
    convert_linears_f16(w, m.stream);

    t0 = Clock::now();
    m.run_backbone_layer(i, w, b, x, h, y);
    if (has_bridge(i)) m.run_anti_causal_bridge(i, w, b, x, h, y);
    if (const auto it = tap_slot.find(i); it != tap_slot.end()) {
      MI_CUDA_CHECK(cudaMemcpyAsync(saved_taps[it->second].data, x.data, x.nbytes(), cudaMemcpyDeviceToDevice, m.stream));
    }
    MI_CUDA_CHECK(cudaStreamSynchronize(m.stream));
    last_compute_s_ += seconds_since(t0);
  }

  if (cancel != nullptr && cancel->load()) throw Cancelled();

  // 2. Upload head group (backbone.norm + pyramid_tap + 4L Bidir + readout)
  t0 = Clock::now();
  auto hw = m.upload_bucket(m.model.head_tensors(), weight_buf, weight_buf_bytes);
  last_load_s_ += seconds_since(t0);
  convert_linears_f16(hw, m.stream);

  t0 = Clock::now();
  // Final backbone OffsetRMSNorm -> x is now h_last
  m.norm_qwen(b, x, hw.at("backbone.norm.weight"), x);

  // FullAttnPyramidTap: softmax(tap_logits) computed on host from mmap
  {
    const weights::TensorInfo& tl = m.model.require_tensor("pyramid_tap.tap_logits");
    const int n_in = c.num_pyramid_inputs();
    std::vector<float> logits(static_cast<std::size_t>(n_in));
    std::memcpy(logits.data(), m.mapped.data() + tl.offset, logits.size() * sizeof(float));
    float max_l = logits[0];
    for (float v : logits) max_l = std::max(max_l, v);
    double sum_e = 0.0;
    std::vector<float> weights_f(static_cast<std::size_t>(n_in));
    for (int k = 0; k < n_in; ++k) {
      weights_f[static_cast<std::size_t>(k)] = std::exp(logits[static_cast<std::size_t>(k)] - max_l);
      sum_e += static_cast<double>(weights_f[static_cast<std::size_t>(k)]);
    }
    for (float& wv : weights_f) wv = static_cast<float>(static_cast<double>(wv) / sum_e);

    runtime::StackScope scope(m.arena);
    Tensor accum = m.arena.alloc_tensor(DType::kF32, {b.tokens, c.dim});
    for (int k = 0; k < n_in; ++k) {
      const Tensor& src = (k < static_cast<int>(saved_taps.size())) ? saved_taps[static_cast<std::size_t>(k)] : x;
      const Tensor& nw = hw.at("pyramid_tap.tap_norms." + std::to_string(k) + ".weight");
      seft_kernels::rms_norm_1c(src, nw, h, m.stream);
      seft_kernels::pyramid_weighted_accum(h, weights_f[static_cast<std::size_t>(k)], accum, k == 0, m.stream);
    }
    kernels::cast(accum, h, m.stream);
    m.lin(b, y, h, hw, "pyramid_tap.proj");
    m.xq_src = nullptr;
    seft_kernels::gated_tanh_residual_add(x, y, hw.at("pyramid_tap.pyramid_gate"), x, m.stream);
  }

  // Optional Concept Cartridge mid-space injection right after pyramid_tap (before 4L bidir blocks).
  if (cartridges != nullptr && cartridges->has_mid()) {
    runtime::StackScope scope(m.arena);
    const std::size_t d = static_cast<std::size_t>(c.dim);
    if (cartridges->mid_seq_len == 0) {
      Tensor mid_dev = m.arena.alloc_tensor(DType::kF32, {c.dim});
      MI_CUDA_CHECK(cudaMemcpyAsync(mid_dev.data, cartridges->mid_broadcast.data(), d * sizeof(float),
                                    cudaMemcpyHostToDevice, m.stream));
      seft_kernels::add_residual_f32(x, mid_dev, x, /*broadcast=*/true, m.stream);
    } else {
      std::vector<float> packed(static_cast<std::size_t>(b.tokens) * d);
      b.for_each_sequence([&](std::int64_t s, std::int64_t e) {
        const std::int64_t slen = e - s;
        float* dst = packed.data() + static_cast<std::size_t>(s) * d;
        std::memcpy(dst, cartridges->mid_seq.data(), static_cast<std::size_t>(slen) * d * sizeof(float));
        if (cartridges->has_mid_broadcast) {
          for (std::int64_t row = 0; row < slen; ++row) {
            for (std::size_t col = 0; col < d; ++col) {
              dst[static_cast<std::size_t>(row) * d + col] += cartridges->mid_broadcast[col];
            }
          }
        }
      });
      Tensor mid_dev = m.arena.alloc_tensor(DType::kF32, {b.tokens, c.dim});
      MI_CUDA_CHECK(cudaMemcpyAsync(mid_dev.data, packed.data(), packed.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, m.stream));
      seft_kernels::add_residual_f32(x, mid_dev, x, /*broadcast=*/false, m.stream);
    }
  }

  // 3. Bidirectional Head Blocks (4 layers)
  for (int blk = 0; blk < c.bidir_depth; ++blk) {
    if (cancel != nullptr && cancel->load()) throw Cancelled();
    m.run_bidir_block(blk, hw, b, x, h, y);
  }

  // 4. Role-Conditioned ProjectionReadout (2048 -> 3072 SwiGLU -> 4096 + role priors)
  {
    seft_kernels::readout_add_role_emb(x, role_ids_dev, hw.at("readout.role_emb.weight"), h, m.stream);
    seft_kernels::rms_norm_1c(h, hw.at("readout.norm.weight"), h, m.stream);
    runtime::StackScope scope(m.arena);
    Tensor gu = m.arena.alloc_tensor(DType::kBF16, {b.tokens, 2 * c.readout_hidden});
    Tensor act = m.arena.alloc_tensor(DType::kBF16, {b.tokens, c.readout_hidden});
    Tensor pred = m.arena.alloc_tensor(DType::kBF16, {b.tokens, c.out_dim});
    m.lin(b, gu, h, hw, "readout.gate_up");
    m.xq_src = nullptr;
    seft_kernels::silu_mul_split2(gu, act, m.stream);
    m.lin(b, pred, act, hw, "readout.out", "readout.out.bias");
    m.xq_src = nullptr;
    const Tensor scale_1d = hw.at("readout.role_scale").reshaped({11});
    seft_kernels::readout_apply_role_prior(pred, role_ids_dev, hw.at("readout.role_mean"), scale_1d, out_dev, m.stream);
  }

  // Optional Concept Cartridge readout injection right after readout (before concept_tokens splicing).
  if (cartridges != nullptr && cartridges->has_out()) {
    runtime::StackScope scope(m.arena);
    const std::size_t d = static_cast<std::size_t>(c.out_dim);
    if (cartridges->out_seq_len == 0) {
      Tensor out_d_dev = m.arena.alloc_tensor(DType::kF32, {c.out_dim});
      MI_CUDA_CHECK(cudaMemcpyAsync(out_d_dev.data, cartridges->out_broadcast.data(), d * sizeof(float),
                                    cudaMemcpyHostToDevice, m.stream));
      seft_kernels::add_residual_f32(out_dev, out_d_dev, out_dev, /*broadcast=*/true, m.stream);
    } else {
      std::vector<float> packed(static_cast<std::size_t>(b.tokens) * d);
      b.for_each_sequence([&](std::int64_t s, std::int64_t e) {
        const std::int64_t slen = e - s;
        float* dst = packed.data() + static_cast<std::size_t>(s) * d;
        std::memcpy(dst, cartridges->out_seq.data(), static_cast<std::size_t>(slen) * d * sizeof(float));
        if (cartridges->has_out_broadcast) {
          for (std::int64_t row = 0; row < slen; ++row) {
            for (std::size_t col = 0; col < d; ++col) {
              dst[static_cast<std::size_t>(row) * d + col] += cartridges->out_broadcast[col];
            }
          }
        }
      });
      Tensor out_d_dev = m.arena.alloc_tensor(DType::kF32, {b.tokens, c.out_dim});
      MI_CUDA_CHECK(cudaMemcpyAsync(out_d_dev.data, packed.data(), packed.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, m.stream));
      seft_kernels::add_residual_f32(out_dev, out_d_dev, out_dev, /*broadcast=*/false, m.stream);
    }
  }

  MI_CUDA_CHECK(cudaStreamSynchronize(m.stream));
  last_compute_s_ += seconds_since(t0);

  if (m.invalid != nullptr) {
    unsigned flag = 0;
    MI_CUDA_CHECK(cudaMemcpy(&flag, m.invalid, sizeof(flag), cudaMemcpyDeviceToHost));
    if (flag != 0) throw quant::QuantError("seft_comb: a W4A8 group scale of the file is NaN or negative");
  }

  std::vector<std::vector<std::uint16_t>> host_out;
  b.for_each_sequence([&](std::int64_t s, std::int64_t e) {
    const Tensor slice = out_dev.slice0(s, e);
    host_out.emplace_back(static_cast<std::size_t>(slice.numel()));
    MI_CUDA_CHECK(cudaMemcpyAsync(host_out.back().data(), slice.data, slice.nbytes(), cudaMemcpyDeviceToHost, m.stream));
  });
  MI_CUDA_CHECK(cudaStreamSynchronize(m.stream));
  if (cartridges != nullptr && cartridges->total_tokens > 0) {
    for (std::size_t i = 0; i < host_out.size(); ++i) {
      host_out[i] = splice_pre_suffix_bf16(host_out[i], cartridges->tokens_bf16, c.out_dim);
      const std::int64_t got_len = static_cast<std::int64_t>(host_out[i].size() / static_cast<std::size_t>(c.out_dim));
      if (got_len != out_cu[i + 1] - out_cu[i]) {
        fail("internal: spliced sequence length mismatch");
      }
    }
  }
  return host_out;
}

}  // namespace mi::qwen35_text
