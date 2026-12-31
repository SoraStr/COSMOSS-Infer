// Offline grouped ConvRot256 W4A8 / W6A8 weight quantizer (see grouped_w4a8.h).
#include "weights/quant/grouped_w4a8.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "weights/quant/quant_codec.h"

namespace mi::quant {
namespace {

constexpr int kRotGroup = 256;
constexpr float kInv127 = 1.0f / 127.0f;
constexpr float kMinChannelScale = 1e-30f;
constexpr float kE4M3Max = 448.0f;
constexpr int kE4M3MaxCode = 126;  // 0x7E; 0x7F is NaN
constexpr float kLloydMaxLevel = 127.0f;

// Symmetric 16-level Lloyd-Max centroids for N(0, 1), normalized to max == 1.0 (Max 1960).
constexpr std::array<double, 16> kGauss16Init = {
    -1.0,      -0.757154, -0.592110, -0.459710, -0.344874, -0.240358, -0.142026, -0.046988,
    0.046988,  0.142026,  0.240358,  0.344874,  0.459710,  0.592110,  0.757154,  1.0,
};

[[noreturn]] void fail(const std::string& msg) { throw std::invalid_argument("mi::quant::grouped_w4a8: " + msg); }

const std::array<float, 127>& e4m3_lut() {
  static const auto lut = [] {
    std::array<float, 127> t{};
    for (int c = 0; c <= kE4M3MaxCode; ++c) t[static_cast<std::size_t>(c)] = e4m3_to_float(static_cast<std::uint8_t>(c));
    return t;
  }();
  return lut;
}

int decode_int8_level(float level, float s_rel) {
  const float v = std::nearbyint(level * s_rel);
  return static_cast<int>(std::clamp(v, -127.0f, 127.0f));
}

// Finds the largest e4m3fn code <= upper with max_level * lut[c] <= 127.5 (never clips a symmetric max level past 127
// only from e4m3 rounding up when we don't want overflow in absmax mode).
int clamp_absmax_code(int code, float max_level) {
  const auto& lut = e4m3_lut();
  while (code > 0 && std::nearbyint(max_level * lut[static_cast<std::size_t>(code)]) > 127.0f) --code;
  return code;
}

// Fits a symmetric 16-entry codebook in [-127, 127] on a deterministic stride-sampled subset of group-normalized
// rotated weights z = x / max(|x_g|). Deterministic across thread counts.
std::vector<float> fit_lloyd_max_codebook(const std::uint16_t* w_bf16, std::int64_t n, std::int64_t k, int group_size) {
  constexpr std::int64_t kMaxSampleRows = 256;
  constexpr std::int64_t kMaxSamples = 262144;
  const std::int64_t row_step = std::max<std::int64_t>(1, n / kMaxSampleRows);
  const std::int64_t sampled_rows = (n + row_step - 1) / row_step;
  const std::int64_t total_groups_per_row = k / group_size;
  const std::int64_t groups_total = sampled_rows * total_groups_per_row;
  const std::int64_t group_step = std::max<std::int64_t>(1, (groups_total * group_size) / kMaxSamples);

  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(std::min<std::int64_t>(groups_total * group_size, kMaxSamples + group_size)));
  std::vector<float> row(static_cast<std::size_t>(k)), rot(static_cast<std::size_t>(k));
  std::int64_t g_idx = 0;
  for (std::int64_t r = 0; r < n; r += row_step) {
    for (std::int64_t c = 0; c < k; ++c) row[static_cast<std::size_t>(c)] = bf16_to_float(w_bf16[r * k + c]);
    convrot_rows(row.data(), 1, k, kRotGroup, rot.data());
    for (std::int64_t g = 0; g < total_groups_per_row; ++g, ++g_idx) {
      if (g_idx % group_step != 0) continue;
      const float* v = rot.data() + g * group_size;
      float amax = 0.0f;
      for (int j = 0; j < group_size; ++j) amax = std::max(amax, std::fabs(v[j]));
      if (amax <= 0.0f) continue;
      const double inv = 1.0 / static_cast<double>(amax);
      for (int j = 0; j < group_size; ++j) samples.push_back(static_cast<double>(v[j]) * inv);
    }
  }

  std::array<double, 16> cb = kGauss16Init;
  if (samples.size() >= 1024) {
    for (int iter = 0; iter < 16; ++iter) {
      std::array<double, 15> mids{};
      for (int i = 0; i < 15; ++i) mids[static_cast<std::size_t>(i)] = 0.5 * (cb[static_cast<std::size_t>(i)] + cb[static_cast<std::size_t>(i + 1)]);
      std::array<double, 16> sum{};
      std::array<std::int64_t, 16> cnt{};
      for (double z : samples) {
        const auto it = std::lower_bound(mids.begin(), mids.end(), z);
        const auto idx = static_cast<std::size_t>(it - mids.begin());
        sum[idx] += z;
        ++cnt[idx];
      }
      std::array<double, 16> next = cb;
      for (std::size_t i = 0; i < 16; ++i) {
        if (cnt[i] > 0) next[i] = sum[i] / static_cast<double>(cnt[i]);
      }
      // Enforce exact antisymmetry and sorted ascending order.
      for (std::size_t i = 0; i < 8; ++i) {
        const double avg = 0.5 * (next[i] - next[15 - i]);
        cb[i] = avg;
        cb[15 - i] = -avg;
      }
      for (std::size_t i = 1; i < 16; ++i) {
        if (cb[i] < cb[i - 1]) cb[i] = cb[i - 1];
      }
    }
  }
  double max_abs = 0.0;
  for (double v : cb) max_abs = std::max(max_abs, std::fabs(v));
  const double scale = max_abs > 0.0 ? static_cast<double>(kLloydMaxLevel) / max_abs : static_cast<double>(kLloydMaxLevel);
  std::vector<float> out(16);
  for (std::size_t i = 0; i < 16; ++i) out[i] = static_cast<float>(cb[i] * scale);
  // Pin exact symmetric endpoints at -127 / +127 so s_rel <= 1.0 covers the full group range cleanly.
  out[0] = -kLloydMaxLevel;
  out[15] = kLloydMaxLevel;
  return out;
}

// Finds nearest code index in a sorted ascending table of decoded integer levels `levels[0..count-1]` using binary search.
int nearest_code(float x, const int* levels, int count, double* sq_err_out) {
  int lo = 0, hi = count - 1;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (static_cast<float>(levels[mid]) <= x) lo = mid;
    else hi = mid;
  }
  const double d_lo = std::fabs(static_cast<double>(x) - static_cast<double>(levels[lo]));
  const double d_hi = std::fabs(static_cast<double>(x) - static_cast<double>(levels[hi]));
  const int best = d_lo <= d_hi ? lo : hi;
  if (sq_err_out != nullptr) {
    const double d = d_lo <= d_hi ? d_lo : d_hi;
    *sq_err_out += d * d;
  }
  return best;
}

// O(1) nearest uniform code matching clamp(rint((code - zero) * s_rel_f), -127, 127).
int nearest_uniform_code(float x, float s_rel_f, int zero, int nlevels, double* sq_err_out) {
  const int base = static_cast<int>(std::clamp(std::nearbyint(x / s_rel_f) + static_cast<float>(zero), 0.0f,
                                               static_cast<float>(nlevels - 1)));
  int best = base;
  double best_d = std::fabs(static_cast<double>(x) - static_cast<double>(decode_int8_level(static_cast<float>(base - zero), s_rel_f)));
  for (int delta : {-1, 1}) {
    const int c = base + delta;
    if (c < 0 || c >= nlevels) continue;
    const double d = std::fabs(static_cast<double>(x) - static_cast<double>(decode_int8_level(static_cast<float>(c - zero), s_rel_f)));
    if (d < best_d) {
      best_d = d;
      best = c;
    }
  }
  if (sq_err_out != nullptr) *sq_err_out += best_d * best_d;
  return best;
}

void pack_codes_row(const int* codes, std::int64_t k, int bits, std::uint8_t* out) {
  const std::int64_t half = k / 2;
  for (std::int64_t c = 0; c < k; c += 2) {
    const auto lo = static_cast<std::uint8_t>(codes[c] & 0xF);
    const auto hi = static_cast<std::uint8_t>(codes[c + 1] & 0xF);
    out[c / 2] = static_cast<std::uint8_t>(lo | (hi << 4));
  }
  if (bits == 6) {
    std::uint8_t* hi_plane = out + half;
    for (std::int64_t i = 0; i < k / 4; ++i) {
      const std::int64_t c = i * 4;
      const auto b = static_cast<std::uint8_t>(((codes[c] >> 4) & 0x3) | (((codes[c + 1] >> 4) & 0x3) << 2) |
                                               (((codes[c + 2] >> 4) & 0x3) << 4) | (((codes[c + 3] >> 4) & 0x3) << 6));
      hi_plane[i] = b;
    }
  }
}

}  // namespace

bool valid_grouped_w4a8_config(int bits, int group_size, std::int64_t k) {
  if ((bits != 4 && bits != 6) || k <= 0 || k % kRotGroup != 0) return false;
  if (group_size < 4 || (16 % group_size != 0 && group_size % 16 != 0) || k % group_size != 0) return false;
  if (bits == 6 && (k % 32 != 0 || group_size % 16 != 0)) return false;
  return true;
}

std::uint8_t float_to_e4m3_nonneg(float x) {
  if (!std::isfinite(x) || x <= 0.0f) return 0;
  const float clamped = std::min(x, kE4M3Max);
  const auto& lut = e4m3_lut();
  const auto it = std::lower_bound(lut.begin(), lut.end(), clamped);
  if (it == lut.end()) return static_cast<std::uint8_t>(kE4M3MaxCode);
  const int hi = static_cast<int>(it - lut.begin());
  if (hi == 0) return 0;
  const int lo = hi - 1;
  return static_cast<std::uint8_t>((clamped - lut[static_cast<std::size_t>(lo)]) <= (lut[static_cast<std::size_t>(hi)] - clamped) ? lo : hi);
}

GroupedW4A8Weight quantize_grouped_w4a8_bf16(const std::uint16_t* w_bf16, std::int64_t n, std::int64_t k,
                                             const GroupedW4A8Options& opt) {
  if (n <= 0 || !valid_grouped_w4a8_config(opt.bits, opt.group_size, k)) {
    fail("invalid geometry: bits=" + std::to_string(opt.bits) + ", group_size=" + std::to_string(opt.group_size) +
         ", n=" + std::to_string(n) + ", k=" + std::to_string(k));
  }
  if (opt.bits == 6 && opt.codebook != GroupedCodebook::kUniform) fail("6-bit w6a8_int8 supports uniform codebook only");
  for (std::int64_t i = 0; i < n * k; ++i) {
    if ((w_bf16[i] & 0x7F80) == 0x7F80) fail("non-finite weight at index " + std::to_string(i));
  }

  GroupedW4A8Weight out;
  out.bits = opt.bits;
  out.group_size = opt.group_size;
  const std::int64_t row_bytes = k * opt.bits / 8;
  const std::int64_t ng = k / opt.group_size;
  out.packed.resize(static_cast<std::size_t>(n * row_bytes));
  out.s_rel.resize(static_cast<std::size_t>(n * ng));
  out.s_channel.resize(static_cast<std::size_t>(n));

  const bool use_cb = (opt.bits == 4 && opt.codebook == GroupedCodebook::kLloydMax);
  if (use_cb) out.codebook = fit_lloyd_max_codebook(w_bf16, n, k, opt.group_size);

  const int nlevels = 1 << opt.bits;  // 16 or 64
  const int zero = 1 << (opt.bits - 1);
  // Symmetric maximum level magnitude used for s_rel = amax_g / max_level.
  const float max_level = use_cb ? kLloydMaxLevel : static_cast<float>(zero - 1);  // 127 (cb), 7 (w4 unif), 31 (w6 unif)
  std::array<float, 64> raw_levels{};
  for (int i = 0; i < nlevels; ++i) {
    raw_levels[static_cast<std::size_t>(i)] = use_cb ? out.codebook[static_cast<std::size_t>(i)] : static_cast<float>(i - zero);
  }
  const auto& lut = e4m3_lut();

  parallel_for(n, opt.threads, [&](std::int64_t b, std::int64_t e) {
    std::vector<float> row(static_cast<std::size_t>(k)), rot(static_cast<std::size_t>(k)), norm(static_cast<std::size_t>(k));
    std::vector<int> codes(static_cast<std::size_t>(k));
    std::array<int, 64> dec_levels{};
    for (std::int64_t r = b; r < e; ++r) {
      for (std::int64_t c = 0; c < k; ++c) row[static_cast<std::size_t>(c)] = bf16_to_float(w_bf16[r * k + c]);
      convrot_rows(row.data(), 1, k, kRotGroup, rot.data());
      float amax_row = 0.0f;
      for (std::int64_t c = 0; c < k; ++c) amax_row = std::max(amax_row, std::fabs(rot[static_cast<std::size_t>(c)]));
      const float s_ch = std::max(amax_row * kInv127, kMinChannelScale);
      out.s_channel[static_cast<std::size_t>(r)] = s_ch;
      for (std::int64_t c = 0; c < k; ++c) norm[static_cast<std::size_t>(c)] = rot[static_cast<std::size_t>(c)] / s_ch;

      for (std::int64_t g = 0; g < ng; ++g) {
        const float* xg = norm.data() + g * opt.group_size;
        float amax_g = 0.0f;
        for (int j = 0; j < opt.group_size; ++j) amax_g = std::max(amax_g, std::fabs(xg[j]));
        if (amax_g == 0.0f) {
          out.s_rel[static_cast<std::size_t>(r * ng + g)] = 0;
          const int zero_code = use_cb ? 8 : zero;
          for (int j = 0; j < opt.group_size; ++j) codes[static_cast<std::size_t>(g * opt.group_size + j)] = zero_code;
          continue;
        }
        const int c_abs = clamp_absmax_code(static_cast<int>(float_to_e4m3_nonneg(amax_g / max_level)), max_level);
        int best_c = c_abs;
        if (opt.search == GroupedScaleSearch::kMse) {
          // Search nearby e4m3fn codes (down to ~0.45x absmax) scoring exact integer decode error.
          const int c_lo = std::max(1, c_abs - 14);
          const int c_hi = std::min(kE4M3MaxCode, clamp_absmax_code(c_abs + 1, max_level));
          double best_err = std::numeric_limits<double>::infinity();
          for (int c = c_hi; c >= c_lo; --c) {
            const float s_rel_f = lut[static_cast<std::size_t>(c)];
            double err = 0.0;
            if (use_cb) {
              for (int lv = 0; lv < nlevels; ++lv) {
                dec_levels[static_cast<std::size_t>(lv)] = decode_int8_level(raw_levels[static_cast<std::size_t>(lv)], s_rel_f);
              }
              for (int j = 0; j < opt.group_size; ++j) (void)nearest_code(xg[j], dec_levels.data(), nlevels, &err);
            } else {
              for (int j = 0; j < opt.group_size; ++j) (void)nearest_uniform_code(xg[j], s_rel_f, zero, nlevels, &err);
            }
            if (err < best_err) {
              best_err = err;
              best_c = c;
            }
          }
        }
        const float s_rel_f = lut[static_cast<std::size_t>(best_c)];
        out.s_rel[static_cast<std::size_t>(r * ng + g)] = static_cast<std::uint8_t>(best_c);
        if (use_cb) {
          for (int lv = 0; lv < nlevels; ++lv) {
            dec_levels[static_cast<std::size_t>(lv)] = decode_int8_level(raw_levels[static_cast<std::size_t>(lv)], s_rel_f);
          }
          for (int j = 0; j < opt.group_size; ++j) {
            codes[static_cast<std::size_t>(g * opt.group_size + j)] = nearest_code(xg[j], dec_levels.data(), nlevels, nullptr);
          }
        } else {
          for (int j = 0; j < opt.group_size; ++j) {
            codes[static_cast<std::size_t>(g * opt.group_size + j)] = nearest_uniform_code(xg[j], s_rel_f, zero, nlevels, nullptr);
          }
        }
      }
      pack_codes_row(codes.data(), k, opt.bits, out.packed.data() + r * row_bytes);
    }
  });
  return out;
}

}  // namespace mi::quant
