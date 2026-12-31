// Single-file All-in-One COSMOSS checkpoint container (`cosmoss-aio-v1`).
//
// Layout inside a standard `.safetensors` file (zero-copy byte concatenation, no re-quantization):
//   __metadata__:
//     "cosmoss_format":   "cosmoss-aio-v1"
//     "cosmoss_name":     human display name, e.g. "COSMOSS 550A v1.0" / "COSMOSS 550C v1.0" / "COSMOSS 550W v1.0"
//     "cosmoss_variant":  "550a" | "550c" | "550w" | "custom"
//     "cosmoss_defaults": JSON object {tier, attention?, steps, cfg, shift, skip_layers, sampler,
//                                      baked_dmd_lora, has_dmd8}
//     "cosmoss_dit_meta": JSON object (original DiT safetensors __metadata__, optional)
//     "cosmoss_te_meta":  JSON object (original COSMOSS-TE safetensors __metadata__, optional)
//     "cosmoss_vae_meta": JSON object (original VAE safetensors __metadata__, optional)
//   tensors:
//     dit.<name>            DiT weights
//     te.<name>             COSMOSS-TE 2B weights
//     vae.<name>            FLUX.2 VAE decoder weights (F32)
//     dmd8.te.<name>        optional DMD8 time_embedding.safetensors weights
//     dmd8.ds.<name>        optional DMD8 dataspace.safetensors weights
//     meta.tokenizer_json   U8 [N] UTF-8 bytes of tokenizer.json
//
// Every component reader calls `open_aio_component(path, prefix, meta_key)` which returns a
// zero-copy `SafetensorsFile::prefixed_view` when `path` is an AIO checkpoint, or opens `path`
// verbatim for ordinary single-component safetensors files.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "weights/safetensors.h"

namespace mi::weights {

inline constexpr const char* kCosmossAioFormatV1 = "cosmoss-aio-v1";
inline constexpr const char* kCosmossAioFormatKey = "cosmoss_format";
inline constexpr const char* kCosmossAioNameKey = "cosmoss_name";
inline constexpr const char* kCosmossAioVariantKey = "cosmoss_variant";
inline constexpr const char* kCosmossAioDefaultsKey = "cosmoss_defaults";
inline constexpr const char* kCosmossAioDitMetaKey = "cosmoss_dit_meta";
inline constexpr const char* kCosmossAioTeMetaKey = "cosmoss_te_meta";
inline constexpr const char* kCosmossAioVaeMetaKey = "cosmoss_vae_meta";

inline constexpr std::string_view kCosmossAioDitPrefix = "dit.";
inline constexpr std::string_view kCosmossAioTePrefix = "te.";
inline constexpr std::string_view kCosmossAioVaePrefix = "vae.";
inline constexpr std::string_view kCosmossAioDmd8TePrefix = "dmd8.te.";
inline constexpr std::string_view kCosmossAioDmd8DsPrefix = "dmd8.ds.";
inline constexpr std::string_view kCosmossAioTokenizerTensor = "meta.tokenizer_json";

struct CosmossAioDefaults {
  std::string tier;              // "turbo" | "high" | "reference" (empty: unset)
  std::string attention;         // "exact" | "auto" | ... (empty: unset)
  std::string sampler;           // "dataspace" | "euler" | ... (empty: unset)
  std::optional<int> steps;
  std::optional<double> cfg;
  std::optional<double> shift;
  std::optional<std::vector<int>> skip_layers;
  bool baked_dmd_lora = false;
  bool has_dmd8 = false;
};

struct CosmossAioInfo {
  std::filesystem::path path;
  std::string name;
  std::string variant;
  CosmossAioDefaults defaults;
  std::map<std::string, std::string> dit_meta;
  std::map<std::string, std::string> te_meta;
  std::map<std::string, std::string> vae_meta;
  bool has_dit = false;
  bool has_te = false;
  bool has_vae = false;
  bool has_dmd8_te = false;
  bool has_dmd8_ds = false;
  bool has_tokenizer = false;
};

bool is_cosmoss_aio_file(const SafetensorsFile& st);
bool is_cosmoss_aio_file(const std::filesystem::path& path);

// Parses `__metadata__` and checks component presence for a `cosmoss-aio-v1` file.
// Throws FormatError on invalid metadata JSON or wrong format.
CosmossAioInfo parse_cosmoss_aio_info(const SafetensorsFile& st);
CosmossAioInfo read_cosmoss_aio_info(const std::filesystem::path& path);

// Returns a prefixed view with restored sub-metadata if `st` is `cosmoss-aio-v1`, else returns `st`.
SafetensorsFile aio_component_view(const SafetensorsFile& st, std::string_view prefix, const char* meta_key);

// Opens `path`; if it is `cosmoss-aio-v1`, returns the requested prefixed view with restored metadata.
SafetensorsFile open_aio_component(const std::filesystem::path& path, std::string_view prefix, const char* meta_key);

// Reads the embedded `meta.tokenizer_json` U8 tensor bytes as UTF-8 text.
std::string read_aio_tokenizer_json(const std::filesystem::path& path);
std::string read_aio_tokenizer_json(const SafetensorsFile& st);

// Sums `nbytes` across all tensors in `st` whose names begin with `prefix`.
std::uint64_t aio_component_bytes(const SafetensorsFile& st, std::string_view prefix);

}  // namespace mi::weights
