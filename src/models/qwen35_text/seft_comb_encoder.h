// Native C++20/CUDA SEFT-COMB v8.2 lightweight text encoder (`Qwen3.5-2B` + 5 Interleaved Anti-Causal Bridges
// + 6-tap Full-Attn Pyramid + 4L ZeroInit Bidirectional Head + Role-Conditioned Readout -> BF16 [S, 4096]).
//
// Loaded directly from a single self-contained safetensors file (`--te v82_lite.safetensors`) exported by
// `tools/seft_comb_deploy/export_cpp_te.py`, identified by `__metadata__["mossinfer_te_arch"] == "seft_comb_v6_2b"`.
//
// Memory design:
//   - `backbone.embed_tokens` stays host memory-mapped (0 GiB GPU VRAM; supports BF16 or per-group INT8/FP16 scales).
//   - Each backbone layer (0..23) + optional interleaved bridge is uploaded into ONE reusable layer buffer (~60-120 MiB),
//     followed by the compact head/pyramid/readout group (~140-360 MiB), keeping peak GPU workspace < 500 MiB even on
//     4-6 GB GPUs with zero parking of the 3.3-3.8 GiB P2 DiT!
//   - Supports BF16, INT8 ConvRot256, and W4A8 ConvRot256 (sub1g mixed-precision) linear weights transparently using
//     MossInfer's existing `kernels::quant` and `kernels::Gemm` kernels on sm_75..sm_120.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "models/qwen35_text/quant_text_model.h"
#include "weights/safetensors.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
// Forward-declare cudaStream_t so pure-host unit tests can include this header without CUDA headers.
struct CUstream_st;
using cudaStream_t = CUstream_st*;
#endif

namespace mi::runtime {
class DeviceArena;
}

namespace mi::qwen35_text {

inline constexpr const char* kSeftCombArchV6_2B = "seft_comb_v6_2b";
inline constexpr std::uint32_t kSeftCombNumericsVersion = 1;
inline constexpr const char* kCartridgeFormatV1 = "cosmoss-cartridge-v1";
inline constexpr std::int64_t kMaxCartridgeTokens = 256;
inline constexpr std::int64_t kCartridgeMidDim = 2048;
inline constexpr std::int64_t kCartridgeOutDim = 4096;

// Pure-host Concept Cartridge specification and payload (format: "cosmoss-cartridge-v1").
// Tensors (all optional, at least one required, BF16 or F32, validated finite):
//   - concept_tokens: [R, 4096] or [1, R, 4096] (1 <= R <= 256) -> spliced right before the 7 chat suffix tokens.
//   - concept_mid:    [2048], [1, 2048], or [S, 2048] -> added to h_0 right after pyramid_tap.
//   - concept_out:    [4096], [1, 4096], or [S, 4096] -> added to pred right after readout.
struct CartridgeInput {
  std::filesystem::path path;
  float scale = 1.0f;
};

struct LoadedCartridge {
  std::filesystem::path path;
  float scale = 1.0f;
  std::int64_t num_tokens = 0;
  std::vector<float> concept_tokens;  // [num_tokens, 4096] unscaled F32
  std::int64_t mid_rows = 0;          // 0 if absent, 1 for broadcast, or S
  std::vector<float> concept_mid;     // [mid_rows, 2048] unscaled F32
  std::int64_t out_rows = 0;          // 0 if absent, 1 for broadcast, or S
  std::vector<float> concept_out;     // [out_rows, 4096] unscaled F32
  std::uint64_t identity_hash = 0;    // file stamp + scale + header metadata
};

struct ComposedCartridges {
  std::int64_t total_tokens = 0;
  std::vector<std::uint16_t> tokens_bf16;  // [total_tokens, 4096] scaled and concatenated in CLI order
  bool has_mid_broadcast = false;
  std::vector<float> mid_broadcast;        // [2048] accumulated scaled broadcast
  std::int64_t mid_seq_len = 0;            // 0 if no per-token concept_mid
  std::vector<float> mid_seq;              // [mid_seq_len, 2048] accumulated scaled per-token
  bool has_out_broadcast = false;
  std::vector<float> out_broadcast;        // [4096] accumulated scaled broadcast
  std::int64_t out_seq_len = 0;            // 0 if no per-token concept_out
  std::vector<float> out_seq;              // [out_seq_len, 4096] accumulated scaled per-token
  std::uint64_t identity_hash = 0;

  bool has_mid() const { return has_mid_broadcast || mid_seq_len > 0; }
  bool has_out() const { return has_out_broadcast || out_seq_len > 0; }
  bool has_any() const { return total_tokens > 0 || has_mid() || has_out(); }
};

struct SeftCombConfig {
  std::string arch = kSeftCombArchV6_2B;
  int vocab_size = 248320;
  int dim = 2048;
  int intermediate_size = 6144;
  int num_layers = 24;
  int num_heads = 8;
  int num_kv_heads = 2;
  int head_dim = 256;
  int linear_num_k_heads = 16;
  int linear_num_v_heads = 16;
  int linear_head_dim = 128;
  int conv_kernel = 4;
  int bridge_dim = 1024;
  int bridge_heads = 8;
  std::vector<int> interleaved_layers = {3, 7, 11, 15, 19};
  std::vector<int> pyramid_taps = {3, 7, 11, 15, 19};
  int bidir_depth = 4;
  int bidir_heads = 16;
  int bidir_mlp_dim = 5120;
  int readout_hidden = 3072;
  int out_dim = 4096;
  int embed_bits = 16;        // 16 (BF16) or 8 (per-group symmetric INT8 with FP16 scales)
  int embed_group_size = 64;  // used when embed_bits == 8
  int w4a8_group_size = 16;   // group size for W4A8 ConvRot256 linears (default 16 or 64)

  int gdn_key_dim() const { return linear_num_k_heads * linear_head_dim; }
  int gdn_value_dim() const { return linear_num_v_heads * linear_head_dim; }
  int gdn_conv_dim() const { return 2 * gdn_key_dim() + gdn_value_dim(); }
  int full_qg_dim() const { return 2 * num_heads * head_dim; }
  int full_kv_dim() const { return num_kv_heads * head_dim; }
  int num_pyramid_inputs() const { return static_cast<int>(pyramid_taps.size()) + 1; }
};

// Pure-host inspection helpers (no CUDA dependency):
bool is_seft_comb_file(const weights::SafetensorsFile& st);
bool is_seft_comb_file(const std::filesystem::path& path);

// Parses and strictly validates `__metadata__["mossinfer_te_config"]` and all required tensors of a SEFT-COMB
// single-file safetensors checkpoint. Throws weights::UnsupportedModelError or std::invalid_argument on mismatch.
SeftCombConfig parse_and_validate_seft_comb(const weights::SafetensorsFile& st);

// Builds MOSS chat-template role IDs per packed varlen batch:
//   0 = body tokens, 1..3 = 3 prefix tokens, 4..10 = 7 chat suffix tokens.
// cu_seqlens must satisfy cu[0] == 0 and each sequence length >= 10 (throws std::invalid_argument otherwise).
std::vector<std::int32_t> build_moss_role_ids(std::span<const std::int64_t> cu_seqlens);

// Pure-host Concept Cartridge loader, composer, and pre-suffix splicer (no CUDA dependency):
LoadedCartridge load_concept_cartridge(const std::filesystem::path& path, float scale = 1.0f);
ComposedCartridges compose_cartridges(std::span<const LoadedCartridge> cartridges);
ComposedCartridges load_and_compose_cartridges(std::span<const CartridgeInput> specs);

// Pure-host mirror of tools/seft_comb/comb_encoder.py::_splice_pre_suffix:
// Inserts `insert_tokens` right before the last 7 MOSS chat suffix tokens of `orig_tokens`.
std::vector<std::uint16_t> splice_pre_suffix_bf16(std::span<const std::uint16_t> orig_tokens,
                                                  std::span<const std::uint16_t> insert_tokens,
                                                  std::int64_t dim = kCartridgeOutDim);

// Expands each sequence interval in `cu_seqlens` by `added_per_seq` tokens (e.g. concept_tokens count).
std::vector<std::int64_t> expand_cu_seqlens(std::span<const std::int64_t> cu_seqlens, std::int64_t added_per_seq);

// Host-side linear layout record for a SEFT-COMB file (supports BF16, INT8 ConvRot256, and W4A8 ConvRot256).
struct SeftLinearDesc {
  LinearInfo info;
  const weights::TensorInfo* weight = nullptr;
  const weights::TensorInfo* scale = nullptr;       // INT8 weight_scale [n] F32
  const weights::TensorInfo* s_rel = nullptr;       // W4A8 weight_s_rel [n, k/g] F8_E4M3/U8
  const weights::TensorInfo* s_channel = nullptr;   // W4A8 weight_s_channel [n] F32
  const weights::TensorInfo* codebook = nullptr;    // optional W4A8 codebook [16] F32
  const weights::TensorInfo* bias = nullptr;        // optional BF16 [n] (readout.out.bias)
};

// Opened SEFT-COMB model metadata and byte ranges (host-only, no CUDA allocation).
class SeftCombModel {
 public:
  explicit SeftCombModel(const std::filesystem::path& path);
  explicit SeftCombModel(weights::SafetensorsFile st);

  const std::filesystem::path& path() const { return st_.path(); }
  const weights::SafetensorsFile& safetensors() const { return st_; }
  const SeftCombConfig& config() const { return cfg_; }
  Precision precision() const { return precision_; }
  std::string precision_label() const;

  const SeftLinearDesc* find_linear(std::string_view module) const;
  const weights::TensorInfo& require_tensor(std::string_view name) const;
  const weights::TensorInfo* find_tensor(std::string_view name) const;

  // Byte budgets for planner & workspace sizing:
  std::size_t max_layer_bytes() const { return max_layer_bytes_; }
  std::size_t head_bytes() const { return head_bytes_; }
  std::size_t total_gpu_stream_bytes() const { return total_gpu_stream_bytes_; }
  std::size_t embed_bytes() const { return embed_bytes_; }
  std::int64_t max_grouped_elems() const { return max_grouped_elems_; }
  std::uint64_t identity_hash() const { return identity_hash_; }

  // Layer `i` (0..num_layers-1) tensor list (includes interleaved bridge `i` if present).
  const std::vector<const weights::TensorInfo*>& layer_tensors(int layer) const {
    return layer_tensors_.at(static_cast<std::size_t>(layer));
  }
  // Head tensors: backbone.norm + pyramid_tap + head_blocks + readout.
  const std::vector<const weights::TensorInfo*>& head_tensors() const { return head_tensors_; }

 private:
  weights::SafetensorsFile st_;
  SeftCombConfig cfg_;
  Precision precision_ = Precision::kBF16;
  std::map<std::string, SeftLinearDesc, std::less<>> linears_;
  std::vector<std::vector<const weights::TensorInfo*>> layer_tensors_;
  std::vector<const weights::TensorInfo*> head_tensors_;
  std::size_t max_layer_bytes_ = 0;
  std::size_t head_bytes_ = 0;
  std::size_t total_gpu_stream_bytes_ = 0;
  std::size_t embed_bytes_ = 0;
  std::int64_t max_grouped_elems_ = 0;
  std::uint64_t identity_hash_ = 0;
};

// Device-side numerics id for embedding cache keying.
std::uint64_t seft_comb_numerics_id(Precision precision);

class SeftCombEncoder {
 public:
  static std::size_t workspace_bytes(const SeftCombModel& model, std::span<const std::int64_t> lengths);

  SeftCombEncoder(const SeftCombModel& model, runtime::DeviceArena& arena, cudaStream_t stream);
  ~SeftCombEncoder();
  SeftCombEncoder(const SeftCombEncoder&) = delete;
  SeftCombEncoder& operator=(const SeftCombEncoder&) = delete;

  // Encodes MOSS-formatted token sequences -> host BF16 [S_i * 4096] vectors (matching TextEncoder::encode_to_host).
  // When `cartridges` is non-null, applies concept_mid after pyramid_tap, concept_out after readout, and splices
  // scaled concept_tokens right before the 7 chat suffix tokens (expanding each output length by total_tokens).
  std::vector<std::vector<std::uint16_t>> encode_to_host(const std::vector<std::vector<std::int32_t>>& sequences,
                                                         const std::atomic<bool>* cancel = nullptr,
                                                         const ComposedCartridges* cartridges = nullptr);

  double last_compute_s() const { return last_compute_s_; }
  double last_load_s() const { return last_load_s_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  double last_compute_s_ = 0.0;
  double last_load_s_ = 0.0;
};

}  // namespace mi::qwen35_text
