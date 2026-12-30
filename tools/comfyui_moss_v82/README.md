# ComfyUI-MOSS-Lite-v8.2 (`<1 GiB` GPU Text Encoder)

Drop-in ComfyUI custom node replacing the `18 GiB` Qwen3.5-9B text encoder in **MOSS-Image** workflows with the distilled **SEFT-COMB v8.2 (`<1 GiB` GPU VRAM)** encoder.

- **Zero dependency on `transformers` version** (pure PyTorch Qwen3.5-2B + 5 Interleaved Anti-Causal Bridges + 6-tap Pyramid + 4L Bidir + Role Readout).
- **CPU-mmap `embed_table.safetensors`**: `0 GiB` GPU VRAM for the 248,320-token vocabulary.
- **Supports CUDA, CPU, Apple MPS, and Intel/AMD OpenVINO** (`device = openvino:CPU` / `openvino:GPU`).

## Install

1. Copy this folder (`tools/comfyui_moss_v82`) into `ComfyUI/custom_nodes/comfyui_moss_v82/`.
2. Place your exported `v82_pt_sub1g/` (or `v82_openvino/`) bundle folder inside `ComfyUI/models/text_encoders/`.
3. Restart ComfyUI.

## Nodes

1. **`MOSS-Image Lite v8.2 Encoder Loader (<1 GiB)`** (`MOSSLiteV82Loader`)
   - Point `bundle_path` to your `v82_pt_sub1g` (or `v82_openvino`) directory.
   - Set `offload_after_encode = true` on 4–6 GB GPUs to reclaim even the `0.99 GiB` before DiT sampling.
2. **`MOSS-Image Lite v8.2 Text Encode`** (`MOSSLiteV82TextEncode`)
   - Outputs standard ComfyUI `CONDITIONING` (`[1, S, 4096]` BF16) — wire directly into your MOSS-Image DiT / `KSampler` / `CFGGuider` (8-step DMD `cfg=1.0` only needs one positive node!).
3. **`MOSS-Image Lite Save Conditioning Pair`** (`MOSSLiteV82ConditioningSave`)
   - Optional utility exporting `positive` / `negative` `.safetensors` directly usable by `moss-infer generate --conditioning`.
