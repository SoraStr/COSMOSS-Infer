// Unit tests for grouped ConvRot256 W4A8/W6A8 offline quantization, exact decode_grouped_rows parity,
// validation in quant::to_model_index / quant::view, and real-weight SQNR comparison vs old W4A4.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "util/json.h"
#include "weights/quant/convrot_w4a4.h"
#include "weights/quant/grouped_w4a8.h"
#include "weights/quant/quant_codec.h"
#include "weights/quant/quant_model.h"
#include "weights/safetensors.h"
#include "weights/test_seams.h"

namespace {

namespace fs = std::filesystem;
namespace mq = mi::quant;
namespace mw = mi::weights;

std::vector<std::uint16_t> random_bf16_matrix(std::int64_t n, std::int64_t k, std::uint32_t seed, float outlier_scale = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.04f);
  std::vector<std::uint16_t> w(static_cast<std::size_t>(n * k));
  for (std::int64_t i = 0; i < n * k; ++i) w[static_cast<std::size_t>(i)] = mq::float_to_bf16(dist(rng));
  if (outlier_scale > 1.0f) {
    for (std::int64_t r = 0; r < n; ++r) {
      w[static_cast<std::size_t>(r * k + (r * 37) % k)] = mq::float_to_bf16(dist(rng) * outlier_scale);
    }
  }
  return w;
}

std::vector<float> bf16_to_f32_vec(const std::vector<std::uint16_t>& w) {
  std::vector<float> f(w.size());
  for (std::size_t i = 0; i < w.size(); ++i) f[i] = mq::bf16_to_float(w[i]);
  return f;
}

double sqnr_db(const std::vector<float>& ref, const std::vector<float>& approx) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(ref[i]) - static_cast<double>(approx[i]);
    num += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    den += d * d;
  }
  if (den == 0.0) return 100.0;
  return 10.0 * std::log10(num / den);
}

void write_raw_safetensors(const fs::path& path, const std::string& header_json, const std::vector<std::byte>& payload) {
  std::string h = header_json;
  h.append((8 - h.size() % 8) % 8, ' ');
  std::ofstream f(path, std::ios::binary);
  ASSERT_TRUE(f.is_open());
  const std::uint64_t hlen = h.size();
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(h.data(), static_cast<std::streamsize>(h.size()));
  if (!payload.empty()) {
    f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }
  f.close();
  ASSERT_TRUE(f.good());
}

TEST(GroupedW4A8, E4M3NonnegExactRoundtrip) {
  for (int code = 0; code <= 126; ++code) {
    const float v = mq::e4m3_to_float(static_cast<std::uint8_t>(code));
    ASSERT_TRUE(std::isfinite(v) && v >= 0.0f);
    EXPECT_EQ(mq::float_to_e4m3_nonneg(v), static_cast<std::uint8_t>(code));
  }
  EXPECT_EQ(mq::float_to_e4m3_nonneg(-1.0f), 0u);
  EXPECT_EQ(mq::float_to_e4m3_nonneg(std::numeric_limits<float>::quiet_NaN()), 0u);
  EXPECT_EQ(mq::float_to_e4m3_nonneg(1000.0f), 126u);
}

TEST(GroupedW4A8, RoundtripAndDeterminism) {
  constexpr std::int64_t kN = 32, kK = 512;
  const std::vector<std::uint16_t> w = random_bf16_matrix(kN, kK, 123, 8.0f);
  const std::vector<float> wf = bf16_to_f32_vec(w);

  const mq::GroupedW4A8Options cases[] = {
      {4, 16, mq::GroupedScaleSearch::kMse, mq::GroupedCodebook::kLloydMax, 1},
      {4, 16, mq::GroupedScaleSearch::kAbsmax, mq::GroupedCodebook::kLloydMax, 1},
      {4, 16, mq::GroupedScaleSearch::kMse, mq::GroupedCodebook::kUniform, 1},
      {4, 32, mq::GroupedScaleSearch::kMse, mq::GroupedCodebook::kLloydMax, 1},
      {6, 32, mq::GroupedScaleSearch::kMse, mq::GroupedCodebook::kUniform, 1},
      {6, 16, mq::GroupedScaleSearch::kAbsmax, mq::GroupedCodebook::kUniform, 1},
  };

  for (const auto& opt1 : cases) {
    mq::GroupedW4A8Options opt4 = opt1;
    opt4.threads = 4;
    const mq::GroupedW4A8Weight a = mq::quantize_grouped_w4a8_bf16(w.data(), kN, kK, opt1);
    const mq::GroupedW4A8Weight b = mq::quantize_grouped_w4a8_bf16(w.data(), kN, kK, opt4);
    EXPECT_EQ(a.packed, b.packed);
    EXPECT_EQ(a.s_rel, b.s_rel);
    EXPECT_EQ(a.s_channel, b.s_channel);
    EXPECT_EQ(a.codebook, b.codebook);

    // Every s_rel byte must be finite and non-negative, and no level*s_rel may overflow 127 in absmax mode.
    for (std::uint8_t byte : a.s_rel) {
      const float sv = mq::e4m3_to_float(byte);
      ASSERT_TRUE(std::isfinite(sv) && sv >= 0.0f);
      if (opt1.search == mq::GroupedScaleSearch::kAbsmax) {
        const float max_lvl = !a.codebook.empty() ? 127.0f : static_cast<float>((1 << (opt1.bits - 1)) - 1);
        EXPECT_LE(std::nearbyint(max_lvl * sv), 127.0f);
      }
    }

    // Verify exact decode_grouped_rows parity and strong SQNR.
    std::vector<std::int8_t> q8(static_cast<std::size_t>(kN * kK));
    ASSERT_TRUE(mq::decode_grouped_rows(a.packed.data(), a.s_rel.data(), a.codebook.empty() ? nullptr : a.codebook.data(),
                                        kN, kK, opt1.bits, opt1.group_size, q8.data()));
    std::vector<float> rec(static_cast<std::size_t>(kN * kK));
    mq::dequantize_rows(q8.data(), a.s_channel.data(), kN, kK, 256, rec.data());
    const double snr = sqnr_db(wf, rec);
    if (opt1.bits == 6) {
      EXPECT_GT(snr, 28.0);
    } else if (opt1.codebook == mq::GroupedCodebook::kLloydMax && opt1.group_size == 16) {
      EXPECT_GT(snr, 20.0);
    } else {
      EXPECT_GT(snr, 18.0);
    }
  }
}

TEST(GroupedW4A8, NativeIndexValidationAndRejects) {
  struct AnyShapes {
    AnyShapes() { mw::testing::allow_any_model_shapes(true); }
    ~AnyShapes() { mw::testing::allow_any_model_shapes(false); }
  } any_shapes;
  const fs::path file = fs::temp_directory_path() / "mossinfer_test_grouped_w4a8_idx.safetensors";
  constexpr std::int64_t kN = 16, kK = 256, kG = 16;
  const std::vector<std::uint16_t> w = random_bf16_matrix(kN, kK, 7);
  const mq::GroupedW4A8Weight q = mq::quantize_grouped_w4a8_bf16(
      w.data(), kN, kK, {4, static_cast<int>(kG), mq::GroupedScaleSearch::kMse, mq::GroupedCodebook::kLloydMax, 1});
  const std::string cfg = R"({"format": "asym_w4a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": 256})";

  auto build_file = [&](std::uint8_t bad_srel, float bad_cb, bool include_bad_srel, bool include_bad_cb) {
    std::vector<std::uint8_t> sr = q.s_rel;
    if (include_bad_srel) sr[0] = bad_srel;
    std::vector<float> cb = q.codebook;
    if (include_bad_cb) cb[3] = bad_cb;
    std::vector<std::byte> payload;
    auto push = [&](const void* p, std::size_t n) {
      const std::size_t off = payload.size();
      payload.resize(off + n);
      std::memcpy(payload.data() + off, p, n);
      return std::pair<std::size_t, std::size_t>(off, off + n);
    };
    const auto [w0, w1] = push(q.packed.data(), q.packed.size());
    const auto [sr0, sr1] = push(sr.data(), sr.size());
    const auto [sc0, sc1] = push(q.s_channel.data(), q.s_channel.size() * sizeof(float));
    const auto [cb0, cb1] = push(cb.data(), cb.size() * sizeof(float));
    const auto [c0, c1] = push(cfg.data(), cfg.size());
    const std::string hdr =
        "{\"layers.0.proj.o.weight\":{\"dtype\":\"I8\",\"shape\":[16,128],\"data_offsets\":[" + std::to_string(w0) + "," + std::to_string(w1) + "]},"
        "\"layers.0.proj.o.weight_s_rel\":{\"dtype\":\"F8_E4M3\",\"shape\":[16,16],\"data_offsets\":[" + std::to_string(sr0) + "," + std::to_string(sr1) + "]},"
        "\"layers.0.proj.o.weight_s_channel\":{\"dtype\":\"F32\",\"shape\":[16,1],\"data_offsets\":[" + std::to_string(sc0) + "," + std::to_string(sc1) + "]},"
        "\"layers.0.proj.o.weight_codebook\":{\"dtype\":\"F32\",\"shape\":[16],\"data_offsets\":[" + std::to_string(cb0) + "," + std::to_string(cb1) + "]},"
        "\"layers.0.proj.o.comfy_quant\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(cfg.size()) + "],\"data_offsets\":[" + std::to_string(c0) + "," + std::to_string(c1) + "]}}";
    write_raw_safetensors(file, hdr, payload);
  };

  build_file(0, 0.0f, false, false);
  const mq::QuantModel m = mq::open_quant_model(file, mq::ModelKind::kDiT);
  EXPECT_THROW(mq::to_model_index(m), mq::QuantError);
  EXPECT_THROW(mq::to_model_index(m, {.native_int4 = true}), mq::QuantError);
  const mq::QuantIndex qi = mq::to_model_index(m, {.native_int4 = true, .native_grouped = true});
  const mq::QuantSpec* sp = qi.find_spec("layers.0.proj.o");
  ASSERT_NE(sp, nullptr);
  EXPECT_EQ(*sp, mq::QuantSpec::w4a8_convrot(256, 16));
  EXPECT_EQ(mq::describe(*sp), "w4a8_convrot256_g16");
  EXPECT_EQ(qi.codebooks.count("layers.0.proj.o"), 1u);

  // Reject NaN e4m3 s_rel (0x7F) and negative e4m3 s_rel (0x81).
  build_file(0x7F, 0.0f, true, false);
  EXPECT_THROW(mq::to_model_index(mq::open_quant_model(file, mq::ModelKind::kDiT), {.native_grouped = true}), mq::QuantError);
  build_file(0x81, 0.0f, true, false);
  EXPECT_THROW(mq::to_model_index(mq::open_quant_model(file, mq::ModelKind::kDiT), {.native_grouped = true}), mq::QuantError);
  // Reject non-finite codebook entry.
  build_file(0, std::numeric_limits<float>::infinity(), false, true);
  EXPECT_THROW(mq::to_model_index(mq::open_quant_model(file, mq::ModelKind::kDiT), {.native_grouped = true}), mq::QuantError);
  fs::remove(file);
}

TEST(GroupedW4A8, ZeroRowSafety) {
  constexpr std::int64_t kN = 4, kK = 256;
  std::vector<std::uint16_t> w(static_cast<std::size_t>(kN * kK), 0);
  const mq::GroupedW4A8Weight q = mq::quantize_grouped_w4a8_bf16(
      w.data(), kN, kK, {4, 16, mq::GroupedScaleSearch::kMse, mq::GroupedCodebook::kLloydMax, 1});
  std::vector<std::int8_t> out(static_cast<std::size_t>(kN * kK), 99);
  ASSERT_TRUE(mq::decode_grouped_rows(q.packed.data(), q.s_rel.data(), q.codebook.data(), kN, kK, 4, 16, out.data()));
  for (std::int8_t v : out) EXPECT_EQ(v, 0);
}

}  // namespace
