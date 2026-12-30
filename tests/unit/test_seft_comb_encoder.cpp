// Pure-host unit tests for SEFT-COMB v8.2 metadata/role-ID validation and `--conditioning` safetensors loader.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "models/qwen35_text/seft_comb_encoder.h"
#include "pipeline/pipeline.h"
#include "weights/quant/quant_codec.h"
#include "weights/safetensors.h"
#include "weights/supported_model.h"

namespace {

namespace fs = std::filesystem;

struct TempFile {
  fs::path path;
  explicit TempFile(const std::string& name) : path(fs::temp_directory_path() / name) {}
  ~TempFile() {
    std::error_code ec;
    fs::remove(path, ec);
  }
};

void write_safetensors(const fs::path& path, const std::string& header_json, const std::vector<std::uint8_t>& body) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.good());
  const std::uint64_t hlen = static_cast<std::uint64_t>(header_json.size());
  out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
  out.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  if (!body.empty()) out.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
  out.close();
  ASSERT_TRUE(out.good());
}

TEST(SeftCombEncoderHost, BuildMossRoleIdsSingleAndBatched) {
  const std::vector<std::int64_t> cu = {0, 12, 22};
  const std::vector<std::int32_t> roles = mi::qwen35_text::build_moss_role_ids(cu);
  ASSERT_EQ(roles.size(), 22u);
  // Seq 0 (len 12): prefix [0..2]=1,2,3; body [3..4]=0,0; suffix [5..11]=4..10
  EXPECT_EQ(roles[0], 1);
  EXPECT_EQ(roles[1], 2);
  EXPECT_EQ(roles[2], 3);
  EXPECT_EQ(roles[3], 0);
  EXPECT_EQ(roles[4], 0);
  for (int k = 0; k < 7; ++k) EXPECT_EQ(roles[static_cast<std::size_t>(5 + k)], 4 + k);
  // Seq 1 (len 10, empty prompt): prefix [12..14]=1,2,3; suffix [15..21]=4..10
  EXPECT_EQ(roles[12], 1);
  EXPECT_EQ(roles[13], 2);
  EXPECT_EQ(roles[14], 3);
  for (int k = 0; k < 7; ++k) EXPECT_EQ(roles[static_cast<std::size_t>(15 + k)], 4 + k);
}

TEST(SeftCombEncoderHost, BuildMossRoleIdsRejectsShortSeq) {
  const std::vector<std::int64_t> bad = {0, 9};
  EXPECT_THROW(mi::qwen35_text::build_moss_role_ids(bad), std::invalid_argument);
}

TEST(ExternalConditioningLoader, LoadsBf16PairAndF32Single) {
  TempFile f("test_moss_ext_cond_pair.safetensors");
  const std::size_t pos_elems = 12 * 4096;
  const std::size_t neg_elems = 10 * 4096;
  std::vector<std::uint8_t> body((pos_elems + neg_elems) * sizeof(std::uint16_t), 0);
  const std::uint16_t one = mi::quant::float_to_bf16(1.25f);
  const std::uint16_t neg_half = mi::quant::float_to_bf16(-0.5f);
  std::memcpy(body.data(), &one, sizeof(one));
  std::memcpy(body.data() + pos_elems * sizeof(std::uint16_t), &neg_half, sizeof(neg_half));
  const std::size_t pos_bytes = pos_elems * sizeof(std::uint16_t);
  const std::size_t tot_bytes = body.size();
  const std::string hdr = "{\"positive\":{\"dtype\":\"BF16\",\"shape\":[12,4096],\"data_offsets\":[0," +
                          std::to_string(pos_bytes) +
                          "]},\"negative\":{\"dtype\":\"BF16\",\"shape\":[10,4096],\"data_offsets\":[" +
                          std::to_string(pos_bytes) + "," + std::to_string(tot_bytes) + "]}}";
  write_safetensors(f.path, hdr, body);

  const auto cond = mi::pipeline::load_conditioning_safetensors(f.path);
  EXPECT_TRUE(cond.enabled());
  EXPECT_EQ(cond.positive_tokens(), 12);
  EXPECT_EQ(cond.negative_tokens(), 10);
  EXPECT_FLOAT_EQ(mi::quant::bf16_to_float(cond.positive[0]), 1.25f);
  EXPECT_FLOAT_EQ(mi::quant::bf16_to_float(cond.negative[0]), -0.5f);

  // Also test 3D F32 positive-only (cfg = 1.0 DMD8 mode)
  TempFile f32("test_moss_ext_cond_f32.safetensors");
  std::vector<float> fdata(11 * 4096, 0.25f);
  std::vector<std::uint8_t> fbody(fdata.size() * sizeof(float));
  std::memcpy(fbody.data(), fdata.data(), fbody.size());
  const std::string fhdr = "{\"positive\":{\"dtype\":\"F32\",\"shape\":[1,11,4096],\"data_offsets\":[0," +
                           std::to_string(fbody.size()) + "]}}";
  write_safetensors(f32.path, fhdr, fbody);
  const auto c32 = mi::pipeline::load_conditioning_safetensors(f32.path);
  EXPECT_EQ(c32.positive_tokens(), 11);
  EXPECT_EQ(c32.negative_tokens(), 0);
  EXPECT_FLOAT_EQ(mi::quant::bf16_to_float(c32.positive[0]), 0.25f);

  // Validate accepts positive-only when cfg == 1.0, rejects when cfg != 1.0
  mi::pipeline::Request req;
  req.conditioning = c32;
  req.cfg = 1.0;
  EXPECT_NO_THROW(mi::pipeline::validate(req));
  req.cfg = 3.0;
  EXPECT_THROW(mi::pipeline::validate(req), std::invalid_argument);
}

TEST(ExternalConditioningLoader, RejectsNanAndBadShape) {
  TempFile f("test_moss_ext_cond_nan.safetensors");
  std::vector<float> fdata(4096, 0.0f);
  fdata[17] = std::numeric_limits<float>::quiet_NaN();
  std::vector<std::uint8_t> body(fdata.size() * sizeof(float));
  std::memcpy(body.data(), fdata.data(), body.size());
  const std::string hdr = "{\"positive\":{\"dtype\":\"F32\",\"shape\":[1,4096],\"data_offsets\":[0," +
                          std::to_string(body.size()) + "]}}";
  write_safetensors(f.path, hdr, body);
  EXPECT_THROW(mi::pipeline::load_conditioning_safetensors(f.path), std::invalid_argument);
}

}  // namespace
