#include "pipeline/cosmoss_bundle.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "util/json.h"
#include "util/path.h"
#include "util/regular_file.h"
#include "weights/file_reader.h"
#include "weights/cosmoss_aio.h"
#include "weights/gguf.h"
#include "weights/model_index.h"
#include "weights/safetensors.h"

namespace mi::cli {
namespace {

namespace fs = std::filesystem;

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

bool is_plain_rel_path(std::string_view p) {
  if (p.empty()) return false;
  for (std::size_t start = 0;;) {
    const std::size_t end = p.find('/', start);
    const std::string_view part =
        p.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
    if (part.empty() || part == "." || part == "..") return false;
    for (char c : part) {
      if (c == '\\' || c == ':' || static_cast<unsigned char>(c) < 0x20) return false;
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  const fs::path rel = util::path_from_utf8(p);
  return !rel.is_absolute() && !rel.has_root_path();
}

std::string read_rel_string(const json::Value& obj, std::string_view key, const std::string& def,
                            const fs::path& manifest_path) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null()) return def;
  if (!v->is_string() || !is_plain_rel_path(v->as_string())) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": field '" + std::string(key) +
                                "' must be a plain relative path");
  }
  return v->as_string();
}

fs::path read_optional_rel_path(const json::Value& obj, std::string_view key, const fs::path& dir,
                                const fs::path& manifest_path) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null()) return {};
  if (!v->is_string() || v->as_string().empty()) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": field '" + std::string(key) +
                                "' must be a non-empty relative path string");
  }
  if (!is_plain_rel_path(v->as_string())) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": field '" + std::string(key) +
                                "' must be a plain relative path (no '..', drive, or absolute path)");
  }
  return dir / util::path_from_utf8(v->as_string());
}

int read_pos_int(const json::Value& obj, std::string_view key, int def, const fs::path& manifest_path) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null()) return def;
  if (!v->is_int() || v->as_int() <= 0 || v->as_int() > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": field '" + std::string(key) +
                                "' must be a positive integer");
  }
  return static_cast<int>(v->as_int());
}

double read_nonneg_num(const json::Value& obj, std::string_view key, double def, const fs::path& manifest_path) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null()) return def;
  if (!v->is_number() || !std::isfinite(v->as_double()) || v->as_double() < 0.0) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": field '" + std::string(key) +
                                "' must be a finite non-negative number");
  }
  return v->as_double();
}

bool read_bool(const json::Value& obj, std::string_view key, bool def, const fs::path& manifest_path) {
  const json::Value* v = obj.find(key);
  if (v == nullptr || v->is_null()) return def;
  if (!v->is_bool()) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": field '" + std::string(key) +
                                "' must be a boolean");
  }
  return v->as_bool();
}

std::optional<planner::Tier> tier_from_token(std::string_view text) {
  const std::string low = to_lower_ascii(text);
  if (low.find("w4a8") != std::string::npos || low.find("w6a8") != std::string::npos ||
      low.find("550a") != std::string::npos || low.find("int8") != std::string::npos ||
      low.find("w8a8") != std::string::npos) {
    return planner::Tier::kHigh;
  }
  if (low.find("nvfp4") != std::string::npos || low.find("int4") != std::string::npos ||
      low.find("w4a4") != std::string::npos) {
    return planner::Tier::kTurbo;
  }
  if (low.find("bf16") != std::string::npos || low.find("fp16") != std::string::npos ||
      low.find("f16") != std::string::npos) {
    return planner::Tier::kReference;
  }
  return std::nullopt;
}

std::optional<planner::Tier> tier_from_safetensors(const fs::path& path) {
  if (!util::file_info(path).regular() || weights::is_gguf_file(path)) return std::nullopt;
  try {
    const weights::SafetensorsFile st(path);
    const std::string_view prefixes[] = {"", "model.diffusion_model.", "diffusion_model."};
    // First detect grouped W4A8/W6A8 (weight_s_rel) anywhere in representative early/middle layers: runs INT8 GEMMs -> kHigh.
    for (std::string_view pfx : prefixes) {
      for (const char* mod : {"layers.0.proj.q", "layers.0.proj.qkv", "layers.0.proj.ffn_down", "layers.10.proj.ffn_down"}) {
        if (st.find(std::string(pfx) + mod + ".weight_s_rel") != nullptr) return planner::Tier::kHigh;
      }
    }
    for (std::string_view pfx : prefixes) {
      for (const char* mod : {"layers.0.proj.q", "layers.0.proj.qkv", "layers.0.proj.ffn_down", "layers.10.proj.ffn_down"}) {
        const std::string base = std::string(pfx) + mod;
        if (st.find(base + ".weight_scale_2") != nullptr) return planner::Tier::kTurbo;  // NVFP4
        if (const weights::TensorInfo* w = st.find(base + ".weight"); w != nullptr) {
          if (w->dtype == weights::DType::kU8) return planner::Tier::kTurbo;  // packed NVFP4
          if (w->dtype == weights::DType::kI8) {
            if (w->shape.size() == 2 && w->shape[1] == 1536 && std::string_view(mod).find("ffn_down") == std::string_view::npos) {
              return planner::Tier::kTurbo;  // packed INT4 W4A4 stored as I8
            }
            return planner::Tier::kHigh;
          }
          if (w->dtype == weights::DType::kBF16 || w->dtype == weights::DType::kF16) {
            return planner::Tier::kReference;
          }
        }
      }
    }
  } catch (const std::exception&) {
    return std::nullopt;
  }
  return std::nullopt;
}

bool is_true_value(std::string_view v) {
  while (!v.empty() && (v.front() == ' ' || v.front() == '\t' || v.front() == '\r' || v.front() == '\n')) {
    v.remove_prefix(1);
  }
  while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\r' || v.back() == '\n')) {
    v.remove_suffix(1);
  }
  return to_lower_ascii(v) == "true";
}

}  // namespace

std::optional<fs::path> find_cosmoss_manifest(const fs::path& model_dir, const fs::path& cwd) {
  const fs::path base = model_dir.empty() ? cwd : model_dir;
  if (base.empty()) return std::nullopt;
  const fs::path candidate = base / kCosmossManifestName;
  if (util::file_info(candidate).regular()) return candidate;
  return std::nullopt;
}

CosmossBundle load_cosmoss_bundle(const fs::path& manifest_path) {
  std::string text;
  try {
    const weights::FileReader in(manifest_path);
    if (in.size() > weights::kMaxConfigBytes) {
      throw std::invalid_argument(util::path_utf8(manifest_path) + ": exceeds max config size");
    }
    text.resize(static_cast<std::size_t>(in.size()));
    in.read_at(0, text.data(), text.size());
  } catch (const weights::IoError& e) {
    throw std::invalid_argument(std::string("cannot read ") + e.what());
  }
  json::Value doc;
  try {
    doc = json::parse(text, {.max_values = weights::kMaxConfigValues});
  } catch (const json::ParseError& e) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": malformed JSON: " + e.what());
  }
  if (!doc.is_object()) {
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": root must be a JSON object");
  }
  const json::Value* fmt = doc.find("format");
  if (fmt == nullptr || !fmt->is_string() || fmt->as_string() != kCosmossBundleFormatV1) {
    const std::string got = (fmt != nullptr && fmt->is_string()) ? fmt->as_string() : "<missing>";
    throw std::invalid_argument(util::path_utf8(manifest_path) + ": expected \"format\": \"" +
                                kCosmossBundleFormatV1 + "\", got \"" + got + "\"");
  }

  CosmossBundle b;
  b.dir = manifest_path.parent_path().empty() ? fs::path(".") : manifest_path.parent_path();
  b.format = fmt->as_string();
  b.tokenizer = read_rel_string(doc, "tokenizer", b.tokenizer, manifest_path);
  b.vae = read_rel_string(doc, "vae", b.vae, manifest_path);
  b.text_encoder = read_rel_string(doc, "text_encoder", b.text_encoder, manifest_path);
  b.cartridges_dir = read_rel_string(doc, "cartridges_dir", b.cartridges_dir, manifest_path);

  if (const json::Value* dit = doc.find("dit"); dit != nullptr && !dit->is_null()) {
    if (!dit->is_object()) {
      throw std::invalid_argument(util::path_utf8(manifest_path) + ": 'dit' must be an object");
    }
    b.dit.step8_nvfp4 = read_optional_rel_path(*dit, "8step_nvfp4", b.dir, manifest_path);
    b.dit.step8_int4 = read_optional_rel_path(*dit, "8step_int4", b.dir, manifest_path);
    b.dit.step8_int8 = read_optional_rel_path(*dit, "8step_int8", b.dir, manifest_path);
    b.dit.base_nvfp4 = read_optional_rel_path(*dit, "base_nvfp4", b.dir, manifest_path);
    b.dit.base_int4 = read_optional_rel_path(*dit, "base_int4", b.dir, manifest_path);
    b.dit.base_int8 = read_optional_rel_path(*dit, "base_int8", b.dir, manifest_path);
  }

  if (const json::Value* dmd8 = doc.find("dmd8"); dmd8 != nullptr && !dmd8->is_null()) {
    if (!dmd8->is_object()) {
      throw std::invalid_argument(util::path_utf8(manifest_path) + ": 'dmd8' must be an object");
    }
    b.dmd8.time_embedding = read_optional_rel_path(*dmd8, "time_embedding", b.dir, manifest_path);
    b.dmd8.dataspace = read_optional_rel_path(*dmd8, "dataspace", b.dir, manifest_path);
    b.dmd8.steps = read_pos_int(*dmd8, "steps", b.dmd8.steps, manifest_path);
    b.dmd8.cfg = read_nonneg_num(*dmd8, "cfg", b.dmd8.cfg, manifest_path);
    b.dmd8.baked_lora = read_bool(*dmd8, "baked_lora", b.dmd8.baked_lora, manifest_path);
  }

  if (const json::Value* base_def = doc.find("base_defaults"); base_def != nullptr && !base_def->is_null()) {
    if (!base_def->is_object()) {
      throw std::invalid_argument(util::path_utf8(manifest_path) + ": 'base_defaults' must be an object");
    }
    b.base_defaults.steps = read_pos_int(*base_def, "steps", b.base_defaults.steps, manifest_path);
    b.base_defaults.cfg = read_nonneg_num(*base_def, "cfg", b.base_defaults.cfg, manifest_path);
  }

  return b;
}

planner::Tier infer_tier_from_dit(const fs::path& dit_path, std::string_view dit_key) {
  if (const auto t = tier_from_token(dit_key); t.has_value()) return *t;
  if (const auto t = tier_from_safetensors(dit_path); t.has_value()) return *t;
  if (const auto t = tier_from_token(util::path_utf8(dit_path.filename())); t.has_value()) return *t;
  return planner::Tier::kHigh;
}

CosmossSelection select_cosmoss_dit(const CosmossBundle& bundle, bool image_conditioned, bool nvfp4_available) {
  const auto try_pick = [&](const fs::path& p, std::string_view key, bool is_8step) -> std::optional<CosmossSelection> {
    if (p.empty() || !util::file_info(p).regular()) return std::nullopt;
    CosmossSelection s;
    s.dit = p;
    s.dit_key = std::string(key);
    s.is_8step = is_8step;
    s.inferred_tier = infer_tier_from_dit(p, key);
    return s;
  };

  if (image_conditioned) {
    if (nvfp4_available) {
      if (auto s = try_pick(bundle.dit.base_nvfp4, "base_nvfp4", false)) return *s;
    }
    if (auto s = try_pick(bundle.dit.base_int4, "base_int4", false)) return *s;
    if (auto s = try_pick(bundle.dit.base_int8, "base_int8", false)) return *s;
    throw std::invalid_argument(
        "cosmoss: image-conditioned generation (--init-image, --mask, --hires, or --reference) requires a base DiT "
        "(cosmoss-dit-base-*.safetensors), but none was found in " +
        util::path_utf8(bundle.dir));
  }

  if (nvfp4_available) {
    if (auto s = try_pick(bundle.dit.step8_nvfp4, "8step_nvfp4", true)) return *s;
  }
  if (auto s = try_pick(bundle.dit.step8_int4, "8step_int4", true)) return *s;
  if (auto s = try_pick(bundle.dit.step8_int8, "8step_int8", true)) return *s;
  if (nvfp4_available) {
    if (auto s = try_pick(bundle.dit.base_nvfp4, "base_nvfp4", false)) return *s;
  }
  if (auto s = try_pick(bundle.dit.base_int4, "base_int4", false)) return *s;
  if (auto s = try_pick(bundle.dit.base_int8, "base_int8", false)) return *s;

  throw std::invalid_argument("cosmoss: no existing DiT file declared in " +
                              util::path_utf8(bundle.dir / kCosmossManifestName));
}

bool has_baked_dmd_lora(const std::map<std::string, std::string>& metadata) {
  for (const char* key : {"baked_dmd_lora", "mossinfer_baked_dmd"}) {
    if (const auto it = metadata.find(key); it != metadata.end() && is_true_value(it->second)) return true;
  }
  return false;
}

bool file_has_baked_dmd_lora(const fs::path& dit_path) {
  if (dit_path.empty() || !util::file_info(dit_path).regular() || weights::is_gguf_file(dit_path)) return false;
  try {
    const weights::SafetensorsFile st = weights::open_aio_component(
        dit_path, weights::kCosmossAioDitPrefix, weights::kCosmossAioDitMetaKey);
    return has_baked_dmd_lora(st.metadata());
  } catch (const std::exception&) {
    return false;
  }
}

fs::path resolve_cartridge_path(const fs::path& raw_arg, const CosmossBundle* bundle) {
  if (raw_arg.empty()) throw std::invalid_argument("--cartridge path must not be empty");
  if (util::file_info(raw_arg).regular()) return raw_arg;
  const bool bare_name = !raw_arg.is_absolute() && !raw_arg.has_parent_path();
  if (bundle != nullptr && bare_name) {
    const fs::path cdir = bundle->dir / util::path_from_utf8(bundle->cartridges_dir);
    const fs::path c1 = cdir / raw_arg;
    if (util::file_info(c1).regular()) return c1;
    if (raw_arg.extension() != ".safetensors") {
      fs::path with_ext = raw_arg;
      with_ext += ".safetensors";
      const fs::path c2 = cdir / with_ext;
      if (util::file_info(c2).regular()) return c2;
      throw std::invalid_argument("cartridge not found: tried " + util::path_utf8(raw_arg) + ", " +
                                  util::path_utf8(c1) + ", and " + util::path_utf8(c2));
    }
    throw std::invalid_argument("cartridge not found: tried " + util::path_utf8(raw_arg) + " and " +
                                util::path_utf8(c1));
  }
  throw std::invalid_argument("cartridge not found: " + util::path_utf8(raw_arg));
}

}  // namespace mi::cli
