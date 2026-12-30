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
#include "tools/cli/cosmoss_bundle.h"
#include "weights/model_index.h"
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

struct TempDir {
  fs::path path;
  explicit TempDir(const std::string& name) : path(fs::temp_directory_path() / name) {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path, ec);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void write_text_file(const fs::path& path, const std::string& text) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.good());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.close();
  ASSERT_TRUE(out.good());
}

std::string json_shape(const std::vector<std::int64_t>& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
  return out + "]";
}

struct StTensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

void write_st_bundle(const fs::path& path, const std::vector<std::pair<std::string, std::string>>& meta,
                     const std::vector<StTensorSpec>& tensors) {
  fs::create_directories(path.parent_path());
  std::string hdr = "{";
  bool first = true;
  if (!meta.empty()) {
    hdr += "\"__metadata__\":{";
    for (std::size_t i = 0; i < meta.size(); ++i) {
      if (i) hdr += ",";
      hdr += "\"" + meta[i].first + "\":\"" + meta[i].second + "\"";
    }
    hdr += "}";
    first = false;
  }
  std::vector<std::uint8_t> body;
  for (const StTensorSpec& t : tensors) {
    if (!first) hdr += ",";
    first = false;
    const std::size_t off0 = body.size();
    body.insert(body.end(), t.bytes.begin(), t.bytes.end());
    const std::size_t off1 = body.size();
    hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + json_shape(t.shape) +
           ",\"data_offsets\":[" + std::to_string(off0) + "," + std::to_string(off1) + "]}";
  }
  hdr += "}";
  write_safetensors(path, hdr, body);
}

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> b(v.size() * sizeof(float));
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

std::vector<std::uint8_t> bf16_bytes(const std::vector<float>& v) {
  std::vector<std::uint16_t> q(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) q[i] = mi::quant::float_to_bf16(v[i]);
  std::vector<std::uint8_t> b(q.size() * sizeof(std::uint16_t));
  std::memcpy(b.data(), q.data(), b.size());
  return b;
}

TEST(CosmossBundle, ManifestDiscoveryLoadAndSelection) {
  TempDir d("test_cosmoss_bundle_select");
  TempDir other("test_cosmoss_bundle_other");
  // Empty model_dir checks cwd; explicit model_dir does NOT fall back to cwd.
  EXPECT_FALSE(mi::cli::find_cosmoss_manifest(other.path, d.path).has_value());

  write_text_file(d.path / "cosmoss.json", R"({
    "format": "cosmoss-bundle-v1",
    "tokenizer": "tokenizer.json",
    "vae": "vae.safetensors",
    "text_encoder": "cosmoss-te-2b-w4a8.safetensors",
    "dit": {
      "8step_nvfp4": "dit-8step-nvfp4.safetensors",
      "8step_int4": "dit-8step-int4.safetensors",
      "8step_int8": "dit-8step-int8.safetensors",
      "base_nvfp4": "dit-base-nvfp4.safetensors",
      "base_int4": "dit-base-int4.safetensors",
      "base_int8": "dit-base-int8.safetensors"
    },
    "dmd8": {
      "time_embedding": "dmd8_te.safetensors",
      "dataspace": "dmd8_ds.safetensors",
      "steps": 8,
      "cfg": 1.0,
      "baked_lora": true
    },
    "base_defaults": {"steps": 20, "cfg": 3.0},
    "cartridges_dir": "carts"
  })");

  ASSERT_TRUE(mi::cli::find_cosmoss_manifest("", d.path).has_value());
  ASSERT_TRUE(mi::cli::find_cosmoss_manifest(d.path, other.path).has_value());
  EXPECT_FALSE(mi::cli::find_cosmoss_manifest(other.path, d.path).has_value());

  const auto bundle = mi::cli::load_cosmoss_bundle(d.path / "cosmoss.json");
  EXPECT_EQ(bundle.format, "cosmoss-bundle-v1");
  EXPECT_EQ(bundle.tokenizer, "tokenizer.json");
  EXPECT_EQ(bundle.vae, "vae.safetensors");
  EXPECT_EQ(bundle.text_encoder, "cosmoss-te-2b-w4a8.safetensors");
  EXPECT_EQ(bundle.dmd8.steps, 8);
  EXPECT_DOUBLE_EQ(bundle.dmd8.cfg, 1.0);
  EXPECT_TRUE(bundle.dmd8.baked_lora);
  EXPECT_EQ(bundle.base_defaults.steps, 20);
  EXPECT_DOUBLE_EQ(bundle.base_defaults.cfg, 3.0);
  EXPECT_EQ(bundle.cartridges_dir, "carts");

  // txt2img priority: 8step_nvfp4 (if available) -> 8step_int4 -> 8step_int8 -> base_*
  write_text_file(d.path / "dit-8step-nvfp4.safetensors", "x");
  write_text_file(d.path / "dit-8step-int4.safetensors", "x");
  write_text_file(d.path / "dit-8step-int8.safetensors", "x");
  auto s1 = mi::cli::select_cosmoss_dit(bundle, /*image_conditioned=*/false, /*nvfp4_available=*/true);
  EXPECT_EQ(s1.dit_key, "8step_nvfp4");
  EXPECT_TRUE(s1.is_8step);
  EXPECT_EQ(s1.inferred_tier, mi::planner::Tier::kTurbo);

  auto s2 = mi::cli::select_cosmoss_dit(bundle, false, false);
  EXPECT_EQ(s2.dit_key, "8step_int4");
  EXPECT_TRUE(s2.is_8step);
  EXPECT_EQ(s2.inferred_tier, mi::planner::Tier::kTurbo);

  fs::remove(d.path / "dit-8step-int4.safetensors");
  auto s3 = mi::cli::select_cosmoss_dit(bundle, false, false);
  EXPECT_EQ(s3.dit_key, "8step_int8");
  EXPECT_TRUE(s3.is_8step);
  EXPECT_EQ(s3.inferred_tier, mi::planner::Tier::kHigh);

  // Image-conditioned with no base DiT must fail naming cosmoss-dit-base-*.safetensors
  try {
    (void)mi::cli::select_cosmoss_dit(bundle, /*image_conditioned=*/true, true);
    FAIL() << "expected invalid_argument for missing base DiT";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("cosmoss-dit-base-*.safetensors"), std::string::npos) << e.what();
  }

  write_text_file(d.path / "dit-base-int8.safetensors", "x");
  auto sb = mi::cli::select_cosmoss_dit(bundle, true, true);
  EXPECT_EQ(sb.dit_key, "base_int8");
  EXPECT_FALSE(sb.is_8step);
  EXPECT_EQ(sb.inferred_tier, mi::planner::Tier::kHigh);

  // Bare cartridge name resolution searches <cosmoss_dir>/<cartridges_dir>/<name>[.safetensors]
  write_text_file(d.path / "carts" / "anime.safetensors", "x");
  EXPECT_EQ(mi::cli::resolve_cartridge_path("anime", &bundle), d.path / "carts" / "anime.safetensors");
  EXPECT_THROW(mi::cli::resolve_cartridge_path("missing_cart", &bundle), std::invalid_argument);
}

TEST(CosmossBundle, RejectsBadManifestAndPathTraversal) {
  TempDir d("test_cosmoss_bundle_bad");
  write_text_file(d.path / "cosmoss.json", R"({"format":"wrong-v0"})");
  EXPECT_THROW(mi::cli::load_cosmoss_bundle(d.path / "cosmoss.json"), std::invalid_argument);

  write_text_file(d.path / "cosmoss.json", R"({"format":"cosmoss-bundle-v1","tokenizer":"../escape.json"})");
  EXPECT_THROW(mi::cli::load_cosmoss_bundle(d.path / "cosmoss.json"), std::invalid_argument);
}

TEST(CosmossBundle, BakedDmdLoraMetadataDetectionAndTierInference) {
  EXPECT_TRUE(mi::cli::has_baked_dmd_lora({{"baked_dmd_lora", "true"}}));
  EXPECT_TRUE(mi::cli::has_baked_dmd_lora({{"mossinfer_baked_dmd", "True"}}));
  EXPECT_FALSE(mi::cli::has_baked_dmd_lora({{"baked_dmd_lora", "false"}}));
  EXPECT_FALSE(mi::cli::has_baked_dmd_lora({}));

  TempDir d("test_cosmoss_baked_st");
  const fs::path baked = d.path / "renamed_model.safetensors";
  write_st_bundle(baked, {{"baked_dmd_lora", "true"}},
                  {{"layers.0.proj.q.weight", "U8", {1, 1}, {0}},
                   {"layers.0.proj.q.weight_scale_2", "F32", {1}, f32_bytes({1.0f})}});
  EXPECT_TRUE(mi::cli::file_has_baked_dmd_lora(baked));
  EXPECT_EQ(mi::cli::infer_tier_from_dit(baked), mi::planner::Tier::kTurbo);

  const fs::path plain_i8 = d.path / "renamed_i8.safetensors";
  write_st_bundle(plain_i8, {{"baked_dmd_lora", "false"}}, {{"layers.0.proj.q.weight", "I8", {1, 1}, {0}}});
  EXPECT_FALSE(mi::cli::file_has_baked_dmd_lora(plain_i8));
  EXPECT_EQ(mi::cli::infer_tier_from_dit(plain_i8), mi::planner::Tier::kHigh);

  const fs::path bf16 = d.path / "renamed_bf16.safetensors";
  write_st_bundle(bf16, {}, {{"layers.0.proj.q.weight", "BF16", {1, 1}, bf16_bytes({0.0f})}});
  EXPECT_EQ(mi::cli::infer_tier_from_dit(bf16), mi::planner::Tier::kReference);
}

TEST(CosmossBundle, FlatBundleSkipsMissingConfigsOnlyForCosmossOrAllReplaced) {
  TempDir d("test_flat_cosmoss_bundle");
  // Without cosmoss.json or allow_flat_cosmoss, missing transformer/config.json is rejected.
  EXPECT_THROW(mi::weights::check_supported_bundle(d.path), mi::weights::IndexError);
  EXPECT_NO_THROW(mi::weights::check_supported_bundle(d.path, true, /*allow_flat_cosmoss=*/true));

  mi::weights::ComponentSet all;
  all.add(mi::weights::Component::kTextEncoder)
      .add(mi::weights::Component::kTransformer)
      .add(mi::weights::Component::kVae);
  EXPECT_TRUE(mi::weights::build_index(d.path, {.skip = all}).groups.empty());

  // Partial skip without cosmoss.json still requires transformer/config.json.
  mi::weights::ComponentSet te_dit;
  te_dit.add(mi::weights::Component::kTextEncoder).add(mi::weights::Component::kTransformer);
  EXPECT_THROW(mi::weights::build_index(d.path, {.skip = te_dit}), mi::weights::IndexError);

  // Adding cosmoss.json allows flat bundle checks and skips missing configs when component is skipped.
  write_text_file(d.path / "cosmoss.json", R"({"format":"cosmoss-bundle-v1"})");
  EXPECT_NO_THROW(mi::weights::check_supported_bundle(d.path));
  EXPECT_NO_THROW(mi::weights::build_index(d.path, {.skip = all}));
  // With te_dit only (vae not skipped), missing transformer/config.json is skipped and it advances to missing vae/.
  try {
    (void)mi::weights::build_index(d.path, {.skip = te_dit});
    FAIL() << "expected missing vae error";
  } catch (const mi::weights::IndexError& e) {
    EXPECT_NE(std::string(e.what()).find("vae"), std::string::npos) << e.what();
  }

  // If transformer/config.json IS present, it is still validated.
  write_text_file(d.path / "transformer/config.json", R"({"dim": 2048})");
  EXPECT_THROW(mi::weights::check_supported_bundle(d.path), mi::weights::UnsupportedModelError);
}

TEST(ConceptCartridge, LoadComposeValidateAndSplicePreSuffix) {
  TempDir d("test_cosmoss_cartridges");
  const fs::path c1 = d.path / "c1.safetensors";
  const fs::path c2 = d.path / "c2.safetensors";

  std::vector<float> tok1(2 * 4096, 1.0f);
  std::vector<float> mid1(2048, 2.0f);
  std::vector<float> out1(4096, 3.0f);
  write_st_bundle(c1, {{"format", "cosmoss-cartridge-v1"}},
                  {{"concept_tokens", "BF16", {2, 4096}, bf16_bytes(tok1)},
                   {"concept_mid", "F32", {2048}, f32_bytes(mid1)},
                   {"concept_out", "BF16", {1, 4096}, bf16_bytes(out1)}});

  std::vector<float> tok2(1 * 4096, 4.0f);
  std::vector<float> mid2(10 * 2048, 0.5f);
  write_st_bundle(c2, {{"format", "cosmoss-cartridge-v1"}},
                  {{"concept_tokens", "F32", {1, 1, 4096}, f32_bytes(tok2)},
                   {"concept_mid", "F32", {10, 2048}, f32_bytes(mid2)}});

  const auto l1 = mi::qwen35_text::load_concept_cartridge(c1, 0.5f);
  const auto l1_other = mi::qwen35_text::load_concept_cartridge(c1, 0.75f);
  EXPECT_NE(l1.identity_hash, l1_other.identity_hash);
  EXPECT_EQ(l1.num_tokens, 2);
  EXPECT_EQ(l1.mid_rows, 1);
  EXPECT_EQ(l1.out_rows, 1);

  const auto l2 = mi::qwen35_text::load_concept_cartridge(c2, 2.0f);
  const std::vector<mi::qwen35_text::LoadedCartridge> pair = {l1, l2};
  const auto comp = mi::qwen35_text::compose_cartridges(pair);
  EXPECT_EQ(comp.total_tokens, 3);
  ASSERT_EQ(comp.tokens_bf16.size(), 3u * 4096u);
  EXPECT_FLOAT_EQ(mi::quant::bf16_to_float(comp.tokens_bf16[0]), 0.5f);
  EXPECT_FLOAT_EQ(mi::quant::bf16_to_float(comp.tokens_bf16[4096]), 0.5f);
  EXPECT_FLOAT_EQ(mi::quant::bf16_to_float(comp.tokens_bf16[2 * 4096]), 8.0f);
  ASSERT_TRUE(comp.has_mid_broadcast);
  EXPECT_FLOAT_EQ(comp.mid_broadcast[0], 1.0f);
  EXPECT_EQ(comp.mid_seq_len, 10);
  EXPECT_FLOAT_EQ(comp.mid_seq[0], 1.0f);
  ASSERT_TRUE(comp.has_out_broadcast);
  EXPECT_FLOAT_EQ(comp.out_broadcast[0], 1.5f);
  EXPECT_EQ(comp.out_seq_len, 0);

  // Splice right before the 7 MOSS chat suffix tokens (dim=4 for compact exact verification).
  constexpr std::int64_t kDim = 4;
  std::vector<std::uint16_t> orig(10 * kDim);
  for (std::int64_t r = 0; r < 10; ++r) {
    for (std::int64_t c = 0; c < kDim; ++c) orig[static_cast<std::size_t>(r * kDim + c)] = static_cast<std::uint16_t>(r);
  }
  std::vector<std::uint16_t> ins(2 * kDim);
  for (std::int64_t r = 0; r < 2; ++r) {
    for (std::int64_t c = 0; c < kDim; ++c) ins[static_cast<std::size_t>(r * kDim + c)] = static_cast<std::uint16_t>(100 + r);
  }
  const auto spliced = mi::qwen35_text::splice_pre_suffix_bf16(orig, ins, kDim);
  ASSERT_EQ(spliced.size(), 12u * static_cast<std::size_t>(kDim));
  const std::vector<std::uint16_t> expected_rows = {0, 1, 2, 100, 101, 3, 4, 5, 6, 7, 8, 9};
  for (std::size_t r = 0; r < expected_rows.size(); ++r) {
    EXPECT_EQ(spliced[r * static_cast<std::size_t>(kDim)], expected_rows[r]) << "row " << r;
  }
  const auto short_seq = std::vector<std::uint16_t>(6 * static_cast<std::size_t>(kDim), 0);
  EXPECT_THROW(mi::qwen35_text::splice_pre_suffix_bf16(short_seq, ins, kDim), std::invalid_argument);

  const std::vector<std::int64_t> cu_in = {0, 10, 25};
  const auto cu = mi::qwen35_text::expand_cu_seqlens(cu_in, 3);
  EXPECT_EQ(cu, (std::vector<std::int64_t>{0, 13, 31}));

  // Validation failures: missing format, NaN, bad R (>256), unknown tensor, conflicting seq len
  const fs::path bad_fmt = d.path / "bad_fmt.safetensors";
  write_st_bundle(bad_fmt, {}, {{"concept_mid", "F32", {2048}, f32_bytes(mid1)}});
  EXPECT_THROW(mi::qwen35_text::load_concept_cartridge(bad_fmt), std::invalid_argument);

  const fs::path bad_nan = d.path / "bad_nan.safetensors";
  std::vector<float> mid_nan(2048, 0.0f);
  mid_nan[5] = std::numeric_limits<float>::quiet_NaN();
  write_st_bundle(bad_nan, {{"format", "cosmoss-cartridge-v1"}}, {{"concept_mid", "F32", {2048}, f32_bytes(mid_nan)}});
  EXPECT_THROW(mi::qwen35_text::load_concept_cartridge(bad_nan), std::invalid_argument);

  const fs::path bad_r = d.path / "bad_r.safetensors";
  write_st_bundle(bad_r, {{"format", "cosmoss-cartridge-v1"}},
                  {{"concept_tokens", "BF16", {257, 4096}, bf16_bytes(std::vector<float>(257 * 4096, 0.0f))}});
  EXPECT_THROW(mi::qwen35_text::load_concept_cartridge(bad_r), std::invalid_argument);

  const fs::path bad_name = d.path / "bad_name.safetensors";
  write_st_bundle(bad_name, {{"format", "cosmoss-cartridge-v1"}}, {{"wrong_key", "F32", {2048}, f32_bytes(mid1)}});
  EXPECT_THROW(mi::qwen35_text::load_concept_cartridge(bad_name), std::invalid_argument);

  EXPECT_THROW(mi::qwen35_text::load_concept_cartridge(c1, std::numeric_limits<float>::infinity()), std::invalid_argument);

  const fs::path c3 = d.path / "c3.safetensors";
  write_st_bundle(c3, {{"format", "cosmoss-cartridge-v1"}},
                  {{"concept_mid", "F32", {12, 2048}, f32_bytes(std::vector<float>(12 * 2048, 1.0f))}});
  const auto l3 = mi::qwen35_text::load_concept_cartridge(c3, 1.0f);
  const std::vector<mi::qwen35_text::LoadedCartridge> conflict = {l2, l3};
  EXPECT_THROW(mi::qwen35_text::compose_cartridges(conflict), std::invalid_argument);
}

}  // namespace
