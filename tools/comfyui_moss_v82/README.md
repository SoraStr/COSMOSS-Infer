# ComfyUI-COSMOSS (`<1 GiB` GPU Text Encoder & Concept Cartridges)

Drop-in ComfyUI custom node replacing the `18 GiB` Qwen3.5-9B text encoder in **COSMOSS** / **MOSS-Image** workflows with **COSMOSS-TE 2B (`<1 GiB` GPU VRAM)**.

- **Zero dependency on `transformers` version** — pure PyTorch **Qwen3.5-2B** with **5 Interleaved Anti-Causal Lookahead Bridges** (L3, L7, L11, L15, L19), **6-Scale Multi-Layer Pyramid Tap**, and **4-Layer Bidirectional Refinement Head & Role-Conditioned Readout**, calibrated by **DiT Velocity-Field Distillation**.
- **CPU-mmap `embed_table.safetensors`**: `0 GiB` GPU VRAM for the 248,320-token vocabulary.
- **Hot-pluggable Concept Cartridges** (`cosmoss-cartridge-v1` `.safetensors`): chain one or more tens-of-KB concept cartridges before text encoding without reloading the encoder.
- **Supports CUDA, CPU, Apple MPS, and Intel/AMD OpenVINO** (`device = openvino:CPU` / `openvino:GPU`).

## Install

1. Copy this folder (`tools/comfyui_moss_v82`) into `ComfyUI/custom_nodes/comfyui_moss_v82/`.
2. Place your exported `cosmoss_te_pt_sub1g/` (or OpenVINO IR) bundle directory inside `ComfyUI/models/text_encoders/`.
3. Place optional `cosmoss-cartridge-v1` `.safetensors` files inside `ComfyUI/models/cosmoss/cartridges/`.
4. Restart ComfyUI.

## Nodes (Category: `COSMOSS`)

1. **`COSMOSS Loader (<1 GiB)`** (`COSMOSSLoader` / legacy `MOSSLiteV82Loader`)
   - Point `bundle_path` to your `pt_sub1g` (or `openvino`) encoder bundle directory.
   - Set `offload_after_encode = true` on 4–6 GB GPUs to reclaim even the `<1 GiB` encoder memory before DiT sampling.
2. **`COSMOSS Apply Cartridge`** (`COSMOSSApplyCartridge`)
   - Chain cleanly: `Loader -> Apply Cartridge -> Apply Cartridge -> Text Encode`.
   - Loads a `cosmoss-cartridge-v1` `.safetensors` cartridge (`concept_mid`, `concept_out`, and pre-suffix `concept_tokens`), applies `scale`, and returns a shallow copy without mutating upstream handles. Toggle `enabled` to A/B test instantly.
3. **`COSMOSS Text Encode`** (`COSMOSSTextEncode` / legacy `MOSSLiteV82TextEncode`)
   - Outputs standard ComfyUI `CONDITIONING` (`[1, S, 4096]` BF16) — wire directly into your DiT / `KSampler` / `CFGGuider`.
   - Automatically bypasses cached `empty_negative.safetensors` whenever any cartridge is active.
4. **`COSMOSS Save Conditioning`** (`COSMOSSConditioningSave` / legacy `MOSSLiteV82ConditioningSave`)
   - Exports a `positive` / `negative` `.safetensors` pair directly usable by `moss-infer generate --conditioning`.

> Legacy node class keys (`MOSSLiteV82Loader`, `MOSSLiteV82TextEncode`, `MOSSLiteV82ConditioningSave`) remain registered so existing ComfyUI graphs continue to load unchanged.

## Example Workflows

- [`workflows/cosmoss_8step_txt2img.json`](workflows/cosmoss_8step_txt2img.json) — 8-step DMD text-to-image (`cfg = 1.0`, `cosmoss-dit-8step-int4.safetensors`) with an optional `COSMOSS Apply Cartridge` node in the chain.
- [`workflows/cosmoss_img2img_inpaint.json`](workflows/cosmoss_img2img_inpaint.json) — 20-step base DiT img2img / inpainting (`cfg = 3.0`, `cosmoss-dit-base-int4.safetensors`), since 8-step DMD `dataspace` is txt2img-only.
