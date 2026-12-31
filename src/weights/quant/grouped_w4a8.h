// Offline (CPU) quantization of bf16 weights into the grouped ConvRot256 W4A8 / W6A8 formats (comfy-kitchen
// "asym_w4a8_int8" / "w6a8_int8", decoded on the GPU by kernels::quant::decode_grouped_int8 and on the CPU by
// mi::quant::decode_grouped_rows).
//
// Rotation: W_rot = W · H256 per 256-column group (quant_codec.h regular Hadamard, fp32 column-order sum).
// Channel scale: s_channel[r] = max(absmax(W_rot[r]) * (1/127), 1e-30).
// Normalized row: x[c] = W_rot[r, c] / s_channel[r] in [-127, 127].
//
// 4-bit (asym_w4a8_int8):
//   - kLloydMax (default): per-linear 16-entry symmetric codebook fitted with 1D k-means on group-normalized rotated
//     weights and scaled so max(|cb|) == 127.0f. Scaling the codebook to [-127, 127] keeps every e4m3fn group scale
//     s_rel in [0, 1.0] (right in e4m3fn's highest-precision range) and prevents decode_grouped_int8's integer rounding
//     rint(cb[code] * s_rel) from collapsing distinct Lloyd-Max levels together.
//   - kUniform: no codebook tensor; levels = code - 8 in [-8..7] (codes 1..15 used for symmetric [-7..7]).
//   Packed bytes [n, k/2]: even column = low nibble, odd column = high nibble.
//
// 6-bit (w6a8_int8):
//   - Uniform only (no codebook); levels = code - 32 in [-32..31] (codes 1..63 used for symmetric [-31..31]).
//   Packed bytes [n, 3k/4]: k/2-byte low-nibble plane + k/4-byte top-2-bit plane (matching decode_grouped_int8).
//
// Group scale s_rel (OCP e4m3fn [n, k / group_size]):
//   - kAbsmax: nearest valid non-negative e4m3fn code for max(|x_g|) / max_level, stepped down if needed so
//     clamp(rint(max_level * s_rel), -127, 127) never overflows 127.
//   - kMse (default): searches nearby non-negative e4m3fn codes below and around the absmax code, scoring the exact
//     decoded integer error against x_g (accounts for e4m3fn quantization and decode_grouped_int8's integer rounding).
//
// Deterministic: thread-count independent. Inputs must be finite (throws std::invalid_argument).
#pragma once

#include <cstdint>
#include <vector>

namespace mi::quant {

enum class GroupedScaleSearch { kAbsmax, kMse };
enum class GroupedCodebook { kUniform, kLloydMax };

struct GroupedW4A8Options {
  int bits = 4;                                          // 4 (asym_w4a8_int8) or 6 (w6a8_int8)
  int group_size = 16;                                   // 4-bit: 4,8,16,32,64,128,256; 6-bit: 16,32,64,128,256
  GroupedScaleSearch search = GroupedScaleSearch::kMse;
  GroupedCodebook codebook = GroupedCodebook::kLloydMax; // 4-bit only; 6-bit must be kUniform
  int threads = 0;                                       // 0: hardware concurrency
};

struct GroupedW4A8Weight {
  std::vector<std::uint8_t> packed;     // [n, k * bits / 8]
  std::vector<std::uint8_t> s_rel;      // e4m3fn [n, k / group_size]
  std::vector<float> s_channel;         // F32 [n]
  std::vector<float> codebook;          // F32 [16] when kLloydMax (4-bit), empty otherwise
  int bits = 4;
  int group_size = 16;
};

// Returns true when (bits, group_size, k) satisfies the ConvRot256 + decode_grouped_int8 layout contract.
bool valid_grouped_w4a8_config(int bits, int group_size, std::int64_t k);

// Nearest non-negative finite OCP e4m3fn code (0..126; 0x7F NaN is never returned).
std::uint8_t float_to_e4m3_nonneg(float x);

// Quantizes bf16 weights [n, k] into grouped ConvRot256 W4A8/W6A8. Throws std::invalid_argument on bad options or
// non-finite input weights.
GroupedW4A8Weight quantize_grouped_w4a8_bf16(const std::uint16_t* w_bf16, std::int64_t n, std::int64_t k,
                                             const GroupedW4A8Options& opt = {});

}  // namespace mi::quant
