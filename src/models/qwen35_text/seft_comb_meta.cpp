// Pure-host metadata parsing, strict validation, role-ID assignment, and SeftCombModel loader
// for native SEFT-COMB v8.2 text encoders (zero CUDA dependency; directly unit-testable on host).
#include "models/qwen35_text/seft_comb_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "util/json.h"
#include "util/path.h"
#include "util/regular_file.h"
#include "util/xxh64.h"
#include "weights/file_reader.h"
#include "weights/quant/quant_codec.h"
#include "weights/supported_model.h"

namespace mi::qwen35_text {
namespace {

constexpr std::size_t kTensorAlign = 256;

std::size_t align_up(std::size_t n) { return (n + kTensorAlign - 1) & ~(kTensorAlign - 1); }

[[noreturn]] void fail(const std::string& msg) { throw weights::UnsupportedModelError("seft_comb: " + msg); }

int get_int_or(const json::Value& obj, std::string_view key, int def) {
  const json::Value* v = obj.find(key);
  if (v == nullptr) return def;
  if (!v->is_int()) fail("config field '" + std::string(key) + "' must be an integer");
  const std::int64_t x = v->as_int();
  if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max()) {
    fail("config field '" + std::string(key) + "' out of range");
  }
  return static_cast<int>(x);
}

std::vector<int> get_int_array_or(const json::Value& obj, std::string_view key, std::vector<int> def) {
  const json::Value* v = obj.find(key);
  if (v == nullptr) return def;
  if (!v->is_array()) fail("config field '" + std::string(key) + "' must be an integer array");
  std::vector<int> out;
  for (const json::Value& e : v->as_array()) {
    if (!e.is_int()) fail("config field '" + std::string(key) + "' elements must be integers");
    out.push_back(static_cast<int>(e.as_int()));
  }
  return out;
}

std::string shape_str(const std::vector<std::int64_t>& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
  return out + "]";
}

const weights::TensorInfo& require_exact(const weights::SafetensorsFile& st, const std::string& name,
                                         std::initializer_list<weights::DType> dtypes,
                                         const std::vector<std::int64_t>& shape) {
  const weights::TensorInfo* t = st.find(name);
  if (t == nullptr) fail("missing required tensor '" + name + "'");
  if (std::find(dtypes.begin(), dtypes.end(), t->dtype) == dtypes.end()) {
    fail("tensor '" + name + "' has unexpected dtype " + weights::dtype_name(t->dtype));
  }
  if (t->shape != shape) {
    fail("tensor '" + name + "' has shape " + shape_str(t->shape) + ", expected " + shape_str(shape));
  }
  return *t;
}

SeftLinearDesc inspect_linear(const weights::SafetensorsFile& st, const weights::FileReader& reader,
                              const std::string& module, std::int64_t n, std::int64_t k, int w4a8_group,
                              bool expect_bias, bool& any_int8, bool& any_grouped) {
  using weights::DType;
  const std::string wname = module + ".weight";
  const weights::TensorInfo* wt = st.find(wname);
  if (wt == nullptr) fail("missing linear weight '" + wname + "'");

  SeftLinearDesc desc;
  desc.info.n = n;
  desc.info.k = k;
  desc.weight = wt;

  const auto check_f32_scales = [&](const weights::TensorInfo& t, const std::string& label) {
    if (t.dtype != DType::kF32 || t.shape != std::vector<std::int64_t>{n}) {
      fail("'" + label + "' must be F32 [" + std::to_string(n) + "]");
    }
    std::vector<float> buf(static_cast<std::size_t>(n));
    reader.read_at(t.offset, buf.data(), buf.size() * sizeof(float));
    if (!quant::valid_scales(buf.data(), n)) {
      fail("'" + label + "' contains non-finite or non-positive scale");
    }
  };

  if (wt->dtype == DType::kBF16) {
    if (wt->shape != std::vector<std::int64_t>{n, k}) {
      fail("'" + wname + "' has shape " + shape_str(wt->shape) + ", expected " + shape_str({n, k}));
    }
    desc.info.kind = LinearInfo::Kind::kBF16;
  } else if (wt->dtype == DType::kI8 && st.find(module + ".weight_scale") != nullptr) {
    if (wt->shape != std::vector<std::int64_t>{n, k}) {
      fail("'" + wname + "' has shape " + shape_str(wt->shape) + ", expected " + shape_str({n, k}));
    }
    if (k % 256 != 0 || n % 8 != 0) fail("INT8 ConvRot256 linear '" + module + "' requires K % 256 == 0 and N % 8 == 0");
    desc.info.kind = LinearInfo::Kind::kInt8;
    desc.scale = st.find(module + ".weight_scale");
    check_f32_scales(*desc.scale, desc.scale->name);
    any_int8 = true;
  } else if ((wt->dtype == DType::kU8 || wt->dtype == DType::kI8) && st.find(module + ".weight_s_rel") != nullptr) {
    if (k % 256 != 0 || n % 8 != 0 || k % w4a8_group != 0) {
      fail("W4A8 ConvRot256 linear '" + module + "' has incompatible dimensions for group " + std::to_string(w4a8_group));
    }
    const weights::TensorInfo* sr = st.find(module + ".weight_s_rel");
    const weights::TensorInfo* sc = st.find(module + ".weight_s_channel");
    if (sc == nullptr) fail("W4A8 linear '" + module + "' is missing weight_s_channel");
    if (wt->shape != std::vector<std::int64_t>{n, k / 2}) {
      fail("W4A8 '" + wname + "' has shape " + shape_str(wt->shape) + ", expected " + shape_str({n, k / 2}));
    }
    if ((sr->dtype != DType::kF8E4M3 && sr->dtype != DType::kU8) ||
        sr->shape != std::vector<std::int64_t>{n, k / w4a8_group}) {
      fail("W4A8 '" + sr->name + "' must be F8_E4M3/U8 [" + std::to_string(n) + ", " + std::to_string(k / w4a8_group) +
           "]");
    }
    check_f32_scales(*sc, sc->name);
    desc.info.kind = LinearInfo::Kind::kGrouped;
    desc.info.bits = 4;
    desc.info.group = w4a8_group;
    desc.s_rel = sr;
    desc.s_channel = sc;
    if (const weights::TensorInfo* cb = st.find(module + ".weight_codebook"); cb != nullptr) {
      if (cb->dtype != DType::kF32 || cb->shape != std::vector<std::int64_t>{16}) {
        fail("W4A8 '" + cb->name + "' must be F32 [16]");
      }
      std::vector<float> cbuf(16);
      reader.read_at(cb->offset, cbuf.data(), cbuf.size() * sizeof(float));
      for (float v : cbuf) {
        if (!std::isfinite(v)) fail("W4A8 '" + cb->name + "' has non-finite entry");
      }
      desc.info.codebook = true;
      desc.codebook = cb;
    }
    any_grouped = true;
  } else {
    fail("linear '" + module + "' has unsupported storage dtype " + weights::dtype_name(wt->dtype));
  }

  if (expect_bias) {
    desc.bias = &require_exact(st, module + ".bias", {DType::kBF16}, {n});
  }
  return desc;
}

void push_linear_tensors(const SeftLinearDesc& d, std::vector<const weights::TensorInfo*>& out) {
  out.push_back(d.weight);
  if (d.scale != nullptr) out.push_back(d.scale);
  if (d.s_rel != nullptr) out.push_back(d.s_rel);
  if (d.s_channel != nullptr) out.push_back(d.s_channel);
  if (d.codebook != nullptr) out.push_back(d.codebook);
  if (d.bias != nullptr) out.push_back(d.bias);
}

std::size_t group_aligned_bytes(const std::vector<const weights::TensorInfo*>& ts) {
  std::size_t total = 0;
  for (const weights::TensorInfo* t : ts) total += align_up(static_cast<std::size_t>(t->nbytes));
  return total;
}

}  // namespace

bool is_seft_comb_file(const weights::SafetensorsFile& st) {
  const auto it = st.metadata().find("mossinfer_te_arch");
  return it != st.metadata().end() && it->second == kSeftCombArchV6_2B;
}

bool is_seft_comb_file(const std::filesystem::path& path) {
  if (!util::file_info(path).regular()) return false;
  try {
    const weights::SafetensorsFile st(path);
    return is_seft_comb_file(st);
  } catch (const std::exception&) {
    return false;
  }
}

SeftCombConfig parse_and_validate_seft_comb(const weights::SafetensorsFile& st) {
  if (!is_seft_comb_file(st)) fail("missing or unsupported mossinfer_te_arch metadata");
  SeftCombConfig cfg;
  if (const auto it = st.metadata().find("mossinfer_te_config"); it != st.metadata().end()) {
    json::Value doc;
    try {
      doc = json::parse(it->second, json::ParseLimits{1 << 20});
    } catch (const json::ParseError& e) {
      fail(std::string("malformed mossinfer_te_config JSON: ") + e.what());
    }
    if (!doc.is_object()) fail("mossinfer_te_config must be a JSON object");
    cfg.vocab_size = get_int_or(doc, "vocab_size", cfg.vocab_size);
    cfg.dim = get_int_or(doc, "dim", cfg.dim);
    cfg.intermediate_size = get_int_or(doc, "intermediate_size", cfg.intermediate_size);
    cfg.num_layers = get_int_or(doc, "num_layers", cfg.num_layers);
    cfg.num_heads = get_int_or(doc, "num_heads", cfg.num_heads);
    cfg.num_kv_heads = get_int_or(doc, "num_kv_heads", cfg.num_kv_heads);
    cfg.head_dim = get_int_or(doc, "head_dim", cfg.head_dim);
    cfg.linear_num_k_heads = get_int_or(doc, "linear_num_k_heads", cfg.linear_num_k_heads);
    cfg.linear_num_v_heads = get_int_or(doc, "linear_num_v_heads", cfg.linear_num_v_heads);
    cfg.linear_head_dim = get_int_or(doc, "linear_head_dim", cfg.linear_head_dim);
    cfg.conv_kernel = get_int_or(doc, "conv_kernel", cfg.conv_kernel);
    cfg.bridge_dim = get_int_or(doc, "bridge_dim", cfg.bridge_dim);
    cfg.bridge_heads = get_int_or(doc, "bridge_heads", cfg.bridge_heads);
    cfg.interleaved_layers = get_int_array_or(doc, "interleaved_layers", cfg.interleaved_layers);
    cfg.pyramid_taps = get_int_array_or(doc, "pyramid_taps", cfg.pyramid_taps);
    cfg.bidir_depth = get_int_or(doc, "bidir_depth", cfg.bidir_depth);
    cfg.bidir_heads = get_int_or(doc, "bidir_heads", cfg.bidir_heads);
    cfg.bidir_mlp_dim = get_int_or(doc, "bidir_mlp_dim", cfg.bidir_mlp_dim);
    cfg.readout_hidden = get_int_or(doc, "readout_hidden", cfg.readout_hidden);
    cfg.out_dim = get_int_or(doc, "out_dim", cfg.out_dim);
    cfg.embed_bits = get_int_or(doc, "embed_bits", cfg.embed_bits);
    cfg.embed_group_size = get_int_or(doc, "embed_group_size", cfg.embed_group_size);
    cfg.w4a8_group_size = get_int_or(doc, "w4a8_group_size", cfg.w4a8_group_size);
  }

  // Strict invariants for Qwen3.5-2B + SEFT-COMB v6_interleaved_bidir4
  if (cfg.vocab_size != 248320 || cfg.dim != 2048 || cfg.intermediate_size != 6144 || cfg.num_layers != 24) {
    fail("unexpected Qwen3.5-2B backbone dimensions");
  }
  if (cfg.num_heads != 8 || cfg.num_kv_heads != 2 || cfg.head_dim != 256) {
    fail("unexpected Qwen3.5-2B full-attention dimensions");
  }
  if (cfg.linear_num_k_heads != 16 || cfg.linear_num_v_heads != 16 || cfg.linear_head_dim != 128 ||
      cfg.conv_kernel != 4) {
    fail("unexpected Qwen3.5-2B GDN dimensions");
  }
  if (cfg.bridge_dim != 1024 || cfg.bridge_heads != 8 || cfg.bridge_dim / cfg.bridge_heads != 128) {
    fail("unexpected anti-causal bridge dimensions (expected bridge_dim=1024, bridge_heads=8)");
  }
  if (cfg.bidir_depth < 1 || cfg.bidir_depth > 8 || cfg.bidir_heads != 16 || cfg.dim / cfg.bidir_heads != 128 ||
      cfg.bidir_mlp_dim <= 0 || cfg.bidir_mlp_dim % 256 != 0) {
    fail("unexpected bidirectional head dimensions");
  }
  if (cfg.readout_hidden <= 0 || cfg.readout_hidden % 256 != 0 || cfg.out_dim != 4096) {
    fail("unexpected readout dimensions (expected out_dim=4096)");
  }
  if (cfg.embed_bits != 16 && cfg.embed_bits != 8) fail("embed_bits must be 8 or 16");
  if (cfg.embed_bits == 8 && (cfg.embed_group_size <= 0 || cfg.dim % cfg.embed_group_size != 0)) {
    fail("embed_group_size must divide dim");
  }
  if (cfg.w4a8_group_size < 4 || (16 % cfg.w4a8_group_size != 0 && cfg.w4a8_group_size % 16 != 0) ||
      cfg.dim % cfg.w4a8_group_size != 0) {
    fail("invalid w4a8_group_size");
  }
  for (int idx : cfg.interleaved_layers) {
    if (idx < 0 || idx >= cfg.num_layers - 1) fail("interleaved_layers index out of range");
  }
  for (int idx : cfg.pyramid_taps) {
    if (idx < 0 || idx >= cfg.num_layers - 1) fail("pyramid_taps index out of range");
  }
  return cfg;
}

std::vector<std::int32_t> build_moss_role_ids(std::span<const std::int64_t> cu_seqlens) {
  if (cu_seqlens.size() < 2 || cu_seqlens.front() != 0) {
    throw std::invalid_argument("seft_comb: cu_seqlens must start at 0 with >= 1 sequence");
  }
  const std::int64_t total = cu_seqlens.back();
  if (total < 0) throw std::invalid_argument("seft_comb: negative token count");
  std::vector<std::int32_t> roles(static_cast<std::size_t>(total), 0);
  for (std::size_t s = 0; s + 1 < cu_seqlens.size(); ++s) {
    const std::int64_t start = cu_seqlens[s];
    const std::int64_t end = cu_seqlens[s + 1];
    const std::int64_t len = end - start;
    if (len < 10) {
      throw std::invalid_argument("seft_comb: MOSS prompt must have >= 10 tokens (3 prefix + 7 suffix), got " +
                                  std::to_string(len));
    }
    roles[static_cast<std::size_t>(start + 0)] = 1;
    roles[static_cast<std::size_t>(start + 1)] = 2;
    roles[static_cast<std::size_t>(start + 2)] = 3;
    for (int k = 0; k < 7; ++k) {
      roles[static_cast<std::size_t>(end - 7 + k)] = 4 + k;
    }
  }
  return roles;
}

SeftCombModel::SeftCombModel(const std::filesystem::path& path)
    : st_(path), cfg_(parse_and_validate_seft_comb(st_)) {
  using weights::DType;
  const weights::FileReader reader(path);

  // 1. Validate host-resident embedding table
  if (cfg_.embed_bits == 16) {
    const auto& emb = require_exact(st_, "backbone.embed_tokens.weight", {DType::kBF16}, {cfg_.vocab_size, cfg_.dim});
    embed_bytes_ = static_cast<std::size_t>(emb.nbytes);
  } else {
    const auto& emb = require_exact(st_, "backbone.embed_tokens.weight", {DType::kI8}, {cfg_.vocab_size, cfg_.dim});
    const auto& sc = require_exact(st_, "backbone.embed_tokens.scales", {DType::kF16, DType::kF32},
                                   {cfg_.vocab_size, cfg_.dim / cfg_.embed_group_size});
    embed_bytes_ = static_cast<std::size_t>(emb.nbytes + sc.nbytes);
  }

  bool any_int8 = false;
  bool any_grouped = false;
  auto reg_lin = [&](const std::string& mod, std::int64_t n, std::int64_t k, bool bias,
                     std::vector<const weights::TensorInfo*>& bucket) {
    SeftLinearDesc d = inspect_linear(st_, reader, mod, n, k, cfg_.w4a8_group_size, bias, any_int8, any_grouped);
    if (d.info.kind == LinearInfo::Kind::kGrouped) {
      max_grouped_elems_ = std::max(max_grouped_elems_, n * k);
    }
    push_linear_tensors(d, bucket);
    linears_.emplace(mod, d);
  };

  // 2. Validate 24 backbone layers + interleaved anti-causal bridges
  const std::set<int> bridge_set(cfg_.interleaved_layers.begin(), cfg_.interleaved_layers.end());
  layer_tensors_.resize(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    auto& bucket = layer_tensors_[static_cast<std::size_t>(i)];
    const std::string p = "backbone.layers." + std::to_string(i) + ".";
    bucket.push_back(&require_exact(st_, p + "input_layernorm.weight", {DType::kBF16}, {cfg_.dim}));
    bucket.push_back(&require_exact(st_, p + "post_attention_layernorm.weight", {DType::kBF16}, {cfg_.dim}));
    reg_lin(p + "mlp.gate_proj", cfg_.intermediate_size, cfg_.dim, false, bucket);
    reg_lin(p + "mlp.up_proj", cfg_.intermediate_size, cfg_.dim, false, bucket);
    reg_lin(p + "mlp.down_proj", cfg_.dim, cfg_.intermediate_size, false, bucket);

    if (i % 4 == 3) {
      reg_lin(p + "self_attn.q_proj", cfg_.full_qg_dim(), cfg_.dim, false, bucket);
      reg_lin(p + "self_attn.k_proj", cfg_.full_kv_dim(), cfg_.dim, false, bucket);
      reg_lin(p + "self_attn.v_proj", cfg_.full_kv_dim(), cfg_.dim, false, bucket);
      reg_lin(p + "self_attn.o_proj", cfg_.dim, cfg_.num_heads * cfg_.head_dim, false, bucket);
      bucket.push_back(&require_exact(st_, p + "self_attn.q_norm.weight", {DType::kBF16}, {cfg_.head_dim}));
      bucket.push_back(&require_exact(st_, p + "self_attn.k_norm.weight", {DType::kBF16}, {cfg_.head_dim}));
    } else {
      bucket.push_back(&require_exact(st_, p + "linear_attn.A_log", {DType::kBF16}, {cfg_.linear_num_v_heads}));
      bucket.push_back(&require_exact(st_, p + "linear_attn.dt_bias", {DType::kBF16}, {cfg_.linear_num_v_heads}));
      bucket.push_back(&require_exact(st_, p + "linear_attn.conv1d.weight", {DType::kBF16},
                                      {cfg_.gdn_conv_dim(), 1, cfg_.conv_kernel}));
      reg_lin(p + "linear_attn.in_proj_qkv", cfg_.gdn_conv_dim(), cfg_.dim, false, bucket);
      reg_lin(p + "linear_attn.in_proj_z", cfg_.gdn_value_dim(), cfg_.dim, false, bucket);
      reg_lin(p + "linear_attn.in_proj_b", cfg_.linear_num_v_heads, cfg_.dim, false, bucket);
      reg_lin(p + "linear_attn.in_proj_a", cfg_.linear_num_v_heads, cfg_.dim, false, bucket);
      bucket.push_back(&require_exact(st_, p + "linear_attn.norm.weight", {DType::kBF16}, {cfg_.linear_head_dim}));
      reg_lin(p + "linear_attn.out_proj", cfg_.dim, cfg_.gdn_value_dim(), false, bucket);
    }

    if (bridge_set.count(i) != 0) {
      const std::string bp = "interleaved_bridges." + std::to_string(i) + ".";
      const int bhd = cfg_.bridge_dim / cfg_.bridge_heads;
      bucket.push_back(&require_exact(st_, bp + "norm.weight", {DType::kF32, DType::kBF16}, {cfg_.dim}));
      reg_lin(bp + "qkv", 3 * cfg_.bridge_dim, cfg_.dim, false, bucket);
      bucket.push_back(&require_exact(st_, bp + "q_norm.weight", {DType::kF32, DType::kBF16}, {bhd}));
      bucket.push_back(&require_exact(st_, bp + "k_norm.weight", {DType::kF32, DType::kBF16}, {bhd}));
      reg_lin(bp + "o_proj", cfg_.dim, cfg_.bridge_dim, false, bucket);
    }

    const std::size_t lb = group_aligned_bytes(bucket);
    max_layer_bytes_ = std::max(max_layer_bytes_, lb);
    total_gpu_stream_bytes_ += lb;
  }

  // 3. Validate head group: backbone.norm + pyramid_tap + head_blocks + readout
  head_tensors_.push_back(&require_exact(st_, "backbone.norm.weight", {DType::kBF16}, {cfg_.dim}));

  const int ntaps = cfg_.num_pyramid_inputs();
  for (int t = 0; t < ntaps; ++t) {
    head_tensors_.push_back(&require_exact(st_, "pyramid_tap.tap_norms." + std::to_string(t) + ".weight",
                                           {DType::kF32, DType::kBF16}, {cfg_.dim}));
  }
  head_tensors_.push_back(&require_exact(st_, "pyramid_tap.tap_logits", {DType::kF32}, {ntaps}));
  reg_lin("pyramid_tap.proj", cfg_.dim, cfg_.dim, false, head_tensors_);
  head_tensors_.push_back(&require_exact(st_, "pyramid_tap.pyramid_gate", {DType::kF32}, {cfg_.dim}));

  const int hhd = cfg_.dim / cfg_.bidir_heads;
  for (int b = 0; b < cfg_.bidir_depth; ++b) {
    const std::string hp = "head_blocks." + std::to_string(b) + ".";
    head_tensors_.push_back(&require_exact(st_, hp + "norm1.weight", {DType::kF32, DType::kBF16}, {cfg_.dim}));
    reg_lin(hp + "qkv", 3 * cfg_.dim, cfg_.dim, false, head_tensors_);
    head_tensors_.push_back(&require_exact(st_, hp + "q_norm.weight", {DType::kF32, DType::kBF16}, {hhd}));
    head_tensors_.push_back(&require_exact(st_, hp + "k_norm.weight", {DType::kF32, DType::kBF16}, {hhd}));
    reg_lin(hp + "o_proj", cfg_.dim, cfg_.dim, false, head_tensors_);
    head_tensors_.push_back(&require_exact(st_, hp + "attn_gate", {DType::kF32}, {cfg_.dim}));
    head_tensors_.push_back(&require_exact(st_, hp + "norm2.weight", {DType::kF32, DType::kBF16}, {cfg_.dim}));
    reg_lin(hp + "ffn.gate_up", 2 * cfg_.bidir_mlp_dim, cfg_.dim, false, head_tensors_);
    reg_lin(hp + "ffn.down", cfg_.dim, cfg_.bidir_mlp_dim, false, head_tensors_);
    head_tensors_.push_back(&require_exact(st_, hp + "ffn_gate", {DType::kF32}, {cfg_.dim}));
  }

  head_tensors_.push_back(&require_exact(st_, "readout.role_mean", {DType::kF32}, {11, cfg_.out_dim}));
  head_tensors_.push_back(&require_exact(st_, "readout.role_scale", {DType::kF32}, {11, 1}));
  head_tensors_.push_back(&require_exact(st_, "readout.role_emb.weight", {DType::kBF16}, {11, cfg_.dim}));
  head_tensors_.push_back(&require_exact(st_, "readout.norm.weight", {DType::kF32, DType::kBF16}, {cfg_.dim}));
  reg_lin("readout.gate_up", 2 * cfg_.readout_hidden, cfg_.dim, false, head_tensors_);
  reg_lin("readout.out", cfg_.out_dim, cfg_.readout_hidden, true, head_tensors_);

  head_bytes_ = group_aligned_bytes(head_tensors_);
  total_gpu_stream_bytes_ += head_bytes_;
  precision_ = any_grouped ? Precision::kW4A8 : any_int8 ? Precision::kInt8 : Precision::kBF16;

  // Deterministic identity hash for embedding cache
  Xxh64 h;
  const util::FileInfo fi = util::file_info(path);
  const std::uint64_t fmeta[] = {fi.size, static_cast<std::uint64_t>(fi.mtime_ns), fi.volume, fi.id, fi.id_high};
  h.update(fmeta, sizeof(fmeta));
  for (const auto& [k, v] : st_.metadata()) {
    h.update(k.data(), k.size());
    h.update(v.data(), v.size());
  }
  for (const weights::TensorInfo& t : st_.tensors()) {
    h.update(t.name.data(), t.name.size());
    h.update(&t.dtype, sizeof(t.dtype));
    h.update(t.shape.data(), t.shape.size() * sizeof(std::int64_t));
  }
  identity_hash_ = h.digest();
}

std::string SeftCombModel::precision_label() const {
  return std::string(kSeftCombArchV6_2B) + " (" + precision_name(precision_) + ")";
}

const SeftLinearDesc* SeftCombModel::find_linear(std::string_view module) const {
  const auto it = linears_.find(module);
  return it == linears_.end() ? nullptr : &it->second;
}

const weights::TensorInfo* SeftCombModel::find_tensor(std::string_view name) const { return st_.find(name); }

const weights::TensorInfo& SeftCombModel::require_tensor(std::string_view name) const {
  const weights::TensorInfo* t = st_.find(name);
  if (t == nullptr) fail("missing tensor '" + std::string(name) + "'");
  return *t;
}

}  // namespace mi::qwen35_text
