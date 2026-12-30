// Pure-host COSMOSS turnkey single-folder bundle manifest (`cosmoss.json`), DiT auto-selection,
// tier inference, baked-DMD8 anti-double-apply detection, and Concept Cartridge path resolution.
// Zero CUDA dependency so every helper is directly unit-testable on host.
#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "planner/planner.h"

namespace mi::cli {

inline constexpr const char* kCosmossBundleFormatV1 = "cosmoss-bundle-v1";
inline constexpr const char* kCosmossManifestName = "cosmoss.json";

struct CosmossBundle {
  std::filesystem::path dir;
  std::string format;
  std::string tokenizer = "tokenizer.json";
  std::string vae = "vae.safetensors";
  std::string text_encoder = "cosmoss-te-2b-w4a8.safetensors";

  struct DitVariants {
    std::filesystem::path step8_nvfp4;
    std::filesystem::path step8_int4;
    std::filesystem::path step8_int8;
    std::filesystem::path base_nvfp4;
    std::filesystem::path base_int4;
    std::filesystem::path base_int8;
  } dit;

  struct Dmd8Config {
    std::filesystem::path time_embedding;
    std::filesystem::path dataspace;
    int steps = 8;
    double cfg = 1.0;
    bool baked_lora = true;
  } dmd8;

  struct BaseDefaults {
    int steps = 20;
    double cfg = 3.0;
  } base_defaults;

  std::string cartridges_dir = "cartridges";
};

struct CosmossSelection {
  std::filesystem::path dit;
  std::string dit_key;  // "8step_nvfp4", "8step_int4", "8step_int8", "base_nvfp4", "base_int4", "base_int8"
  bool is_8step = false;
  planner::Tier inferred_tier = planner::Tier::kHigh;
};

// Finds `cosmoss.json`:
//   - If `model_dir` is non-empty, checks ONLY `model_dir / "cosmoss.json"`.
//   - If `model_dir` is empty, checks `cwd / "cosmoss.json"`.
std::optional<std::filesystem::path> find_cosmoss_manifest(
    const std::filesystem::path& model_dir,
    const std::filesystem::path& cwd = std::filesystem::current_path());

// Loads and validates a `format: "cosmoss-bundle-v1"` manifest JSON file.
// Throws std::invalid_argument on malformed JSON, wrong format, or unsafe/invalid fields.
CosmossBundle load_cosmoss_bundle(const std::filesystem::path& manifest_path);

// Infers quality tier from a COSMOSS DiT key, safetensors header, or filename:
//   nvfp4 / int4 -> turbo, int8 -> high, bf16 -> reference.
planner::Tier infer_tier_from_dit(const std::filesystem::path& dit_path, std::string_view dit_key = {});

// Picks the best existing DiT from `bundle`:
//   - txt2img (`!image_conditioned`): 8step_nvfp4 (if nvfp4_available) -> 8step_int4 -> 8step_int8,
//     falling back to base_nvfp4 (if nvfp4_available) -> base_int4 -> base_int8.
//   - image-conditioned (`image_conditioned`): base_nvfp4 (if nvfp4_available) -> base_int4 -> base_int8;
//     throws std::invalid_argument naming `cosmoss-dit-base-*.safetensors` if none exists.
CosmossSelection select_cosmoss_dit(const CosmossBundle& bundle, bool image_conditioned, bool nvfp4_available);

// Checks safetensors `__metadata__` for `"baked_dmd_lora": "true"` or `"mossinfer_baked_dmd": "true"`.
bool has_baked_dmd_lora(const std::map<std::string, std::string>& metadata);
bool file_has_baked_dmd_lora(const std::filesystem::path& dit_path);

// Resolves a `--cartridge` CLI argument:
//   - Uses `raw_arg` directly if it exists as a regular file.
//   - Otherwise, if `bundle != nullptr` and `raw_arg` is a bare name (no directory separators), searches
//     `<bundle.dir>/<bundle.cartridges_dir>/<raw_arg>` and `<...>/<raw_arg>.safetensors`.
// Throws std::invalid_argument if not found.
std::filesystem::path resolve_cartridge_path(const std::filesystem::path& raw_arg, const CosmossBundle* bundle);

}  // namespace mi::cli
