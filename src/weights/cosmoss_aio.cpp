#include "weights/cosmoss_aio.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "util/json.h"
#include "util/path.h"
#include "util/regular_file.h"
#include "weights/file_reader.h"

namespace mi::weights {
namespace {

constexpr std::uint64_t kMaxAioMetaBytes = std::uint64_t{4} << 20;
constexpr std::uint64_t kMaxAioTokenizerBytes = std::uint64_t{64} << 20;

std::map<std::string, std::string> parse_string_map(const SafetensorsFile& st, const char* meta_key) {
  std::map<std::string, std::string> out;
  if (meta_key == nullptr) return out;
  const auto it = st.metadata().find(meta_key);
  if (it == st.metadata().end() || it->second.empty()) return out;
  if (it->second.size() > kMaxAioMetaBytes) {
    throw FormatError(st.path(), "", std::string("metadata '") + meta_key + "' exceeds 4 MiB");
  }
  json::Value doc;
  try {
    doc = json::parse(it->second, {.max_values = 262144});
  } catch (const json::ParseError& e) {
    throw FormatError(st.path(), "", std::string("metadata '") + meta_key + "' is not valid JSON: " + e.what());
  }
  if (!doc.is_object()) {
    throw FormatError(st.path(), "", std::string("metadata '") + meta_key + "' must be a JSON object");
  }
  for (const auto& [k, v] : doc.as_object()) {
    if (!v.is_string()) {
      throw FormatError(st.path(), "", std::string("metadata '") + meta_key + "' entry '" + k + "' must be a string");
    }
    out[k] = v.as_string();
  }
  return out;
}

bool has_prefix(const SafetensorsFile& st, std::string_view prefix) {
  return std::any_of(st.tensors().begin(), st.tensors().end(), [&](const TensorInfo& t) {
    return t.name.size() > prefix.size() && std::string_view(t.name).starts_with(prefix);
  });
}

CosmossAioDefaults parse_defaults(const SafetensorsFile& st) {
  CosmossAioDefaults d;
  const auto it = st.metadata().find(kCosmossAioDefaultsKey);
  if (it == st.metadata().end() || it->second.empty()) return d;
  json::Value doc;
  try {
    doc = json::parse(it->second, {.max_values = 4096});
  } catch (const json::ParseError& e) {
    throw FormatError(st.path(), "", std::string("metadata 'cosmoss_defaults' is not valid JSON: ") + e.what());
  }
  if (!doc.is_object()) {
    throw FormatError(st.path(), "", "metadata 'cosmoss_defaults' must be a JSON object");
  }
  const auto get_str = [&](const char* key, std::string& dst) {
    if (const json::Value* v = doc.find(key); v != nullptr && !v->is_null()) {
      if (!v->is_string()) throw FormatError(st.path(), "", std::string("cosmoss_defaults.") + key + " must be a string");
      dst = v->as_string();
    }
  };
  const auto get_bool = [&](const char* key, bool& dst) {
    if (const json::Value* v = doc.find(key); v != nullptr && !v->is_null()) {
      if (!v->is_bool()) throw FormatError(st.path(), "", std::string("cosmoss_defaults.") + key + " must be a boolean");
      dst = v->as_bool();
    }
  };
  get_str("tier", d.tier);
  get_str("attention", d.attention);
  get_str("sampler", d.sampler);
  get_bool("baked_dmd_lora", d.baked_dmd_lora);
  get_bool("has_dmd8", d.has_dmd8);
  if (const json::Value* v = doc.find("steps"); v != nullptr && !v->is_null()) {
    if (!v->is_number()) throw FormatError(st.path(), "", "cosmoss_defaults.steps must be an integer");
    const std::int64_t s = v->as_int();
    if (s < 1 || s > 1000) throw FormatError(st.path(), "", "cosmoss_defaults.steps out of range [1, 1000]");
    d.steps = static_cast<int>(s);
  }
  if (const json::Value* v = doc.find("cfg"); v != nullptr && !v->is_null()) {
    if (!v->is_number()) throw FormatError(st.path(), "", "cosmoss_defaults.cfg must be a number");
    d.cfg = v->as_double();
  }
  if (const json::Value* v = doc.find("shift"); v != nullptr && !v->is_null()) {
    if (!v->is_number()) throw FormatError(st.path(), "", "cosmoss_defaults.shift must be a number");
    d.shift = v->as_double();
  }
  if (const json::Value* v = doc.find("skip_layers"); v != nullptr && !v->is_null()) {
    if (!v->is_array()) throw FormatError(st.path(), "", "cosmoss_defaults.skip_layers must be an array");
    std::vector<int> layers;
    for (const json::Value& item : v->as_array()) {
      if (!item.is_number()) throw FormatError(st.path(), "", "cosmoss_defaults.skip_layers entries must be integers");
      const std::int64_t l = item.as_int();
      if (l < 0 || l > std::numeric_limits<int>::max()) {
        throw FormatError(st.path(), "", "cosmoss_defaults.skip_layers entry out of range");
      }
      layers.push_back(static_cast<int>(l));
    }
    d.skip_layers = std::move(layers);
  }
  return d;
}

}  // namespace

bool is_cosmoss_aio_file(const SafetensorsFile& st) {
  const auto it = st.metadata().find(kCosmossAioFormatKey);
  return it != st.metadata().end() && it->second == kCosmossAioFormatV1;
}

bool is_cosmoss_aio_file(const std::filesystem::path& path) {
  if (!util::file_info(path).regular()) return false;
  // Quick extension guard avoids reading headers of unrelated non-safetensors files.
  if (path.extension() != ".safetensors") return false;
  try {
    const SafetensorsFile st(path);
    return is_cosmoss_aio_file(st);
  } catch (const std::exception&) {
    return false;
  }
}

CosmossAioInfo parse_cosmoss_aio_info(const SafetensorsFile& st) {
  if (!is_cosmoss_aio_file(st)) {
    throw FormatError(st.path(), "", "not a cosmoss-aio-v1 checkpoint");
  }
  CosmossAioInfo info;
  info.path = st.path();
  if (const auto it = st.metadata().find(kCosmossAioNameKey); it != st.metadata().end()) info.name = it->second;
  if (const auto it = st.metadata().find(kCosmossAioVariantKey); it != st.metadata().end()) info.variant = it->second;
  info.defaults = parse_defaults(st);
  info.dit_meta = parse_string_map(st, kCosmossAioDitMetaKey);
  info.te_meta = parse_string_map(st, kCosmossAioTeMetaKey);
  info.vae_meta = parse_string_map(st, kCosmossAioVaeMetaKey);
  info.has_dit = has_prefix(st, kCosmossAioDitPrefix);
  info.has_te = has_prefix(st, kCosmossAioTePrefix);
  info.has_vae = has_prefix(st, kCosmossAioVaePrefix);
  info.has_dmd8_te = has_prefix(st, kCosmossAioDmd8TePrefix);
  info.has_dmd8_ds = has_prefix(st, kCosmossAioDmd8DsPrefix);
  info.has_tokenizer = st.find(kCosmossAioTokenizerTensor) != nullptr;
  return info;
}

CosmossAioInfo read_cosmoss_aio_info(const std::filesystem::path& path) {
  const SafetensorsFile st(path);
  return parse_cosmoss_aio_info(st);
}

SafetensorsFile aio_component_view(const SafetensorsFile& st, std::string_view prefix, const char* meta_key) {
  if (!is_cosmoss_aio_file(st)) return st;
  std::map<std::string, std::string> meta = parse_string_map(st, meta_key);
  SafetensorsFile view = st.prefixed_view(prefix, std::move(meta));
  if (view.tensors().empty()) {
    throw FormatError(st.path(), "", "cosmoss-aio-v1 checkpoint has no tensors under prefix '" + std::string(prefix) + "'");
  }
  return view;
}

SafetensorsFile open_aio_component(const std::filesystem::path& path, std::string_view prefix, const char* meta_key) {
  const SafetensorsFile st(path);
  return aio_component_view(st, prefix, meta_key);
}

std::string read_aio_tokenizer_json(const SafetensorsFile& st) {
  const TensorInfo* t = st.find(kCosmossAioTokenizerTensor);
  if (t == nullptr) {
    throw FormatError(st.path(), std::string(kCosmossAioTokenizerTensor), "missing embedded tokenizer JSON tensor");
  }
  if (t->dtype != DType::kU8 || t->shape.size() != 1) {
    throw FormatError(st.path(), t->name, "embedded tokenizer tensor must be 1D U8");
  }
  if (t->nbytes == 0 || t->nbytes > kMaxAioTokenizerBytes) {
    throw FormatError(st.path(), t->name, "embedded tokenizer tensor size out of range (1..64 MiB)");
  }
  std::string out(static_cast<std::size_t>(t->nbytes), '\0');
  FileReader(st.path()).read_at(t->offset, out.data(), out.size());
  return out;
}

std::string read_aio_tokenizer_json(const std::filesystem::path& path) {
  const SafetensorsFile st(path);
  return read_aio_tokenizer_json(st);
}

std::uint64_t aio_component_bytes(const SafetensorsFile& st, std::string_view prefix) {
  std::uint64_t total = 0;
  for (const TensorInfo& t : st.tensors()) {
    if (t.name.size() > prefix.size() && std::string_view(t.name).starts_with(prefix)) total += t.nbytes;
  }
  return total;
}

}  // namespace mi::weights
