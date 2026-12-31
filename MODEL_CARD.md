---
license: apache-2.0
language:
  - en
  - zh
pipeline_tag: text-to-image
library_name: cosmoss
base_model:
  - OpenMOSS-Team/MOSS-Image-Base
  - Qwen/Qwen3.5-2B
  - lodestones/MOSS-Image-Base-8-steps-dmd
base_model_relation: quantized
tags:
  - text-to-image
  - cosmoss
  - moss-image
  - diffusion
  - dit
  - distilled
  - dmd
  - quantization
  - nvfp4
  - int4
  - int8
  - w4a8
  - bilingual
  - comfyui
  - mlx
  - cpp
  - cuda
---

# COSMOSS (`COSMOSS-Image`)

**Single-file `.safetensors` MOSS-Image distributions powered by `<1 GiB` GPU `COSMOSS-TE 2B` — zero Python, drag-and-run.**

- **`COSMOSS 550A v1.0`** (`cosmoss-550a-v1.0.safetensors`, **5.3G** / **`5.286 GiB`** on disk, **Universal RTX 20–50 W4A8**, 8 steps / `CFG=1`, `sha256: ddd1f5b2...e92316`): `168 int8_convrot256` (all 42 layers' attention `qkv`/`o`) + `84 w4a8_convrot256_g32` (all FFN linears, 4-bit antisymmetric Lloyd-Max MSE, decoded to INT8 Tensor Cores via `decode_grouped_int8`). Measured `1024x1024` standalone: cold first image **`1.047 s`** (`load 0.927 s`), warm **`0.866 s`** (`denoise 0.752 s`, `0.093 s/step`), **`5.37 GiB` peak GPU VRAM** (`arena 5.29 GiB`, `host 0.68–0.69 GiB`).
- **`COSMOSS 550C v1.0`** (`cosmoss-550c-v1.0.safetensors`, **6.7G** on disk, **Universal RTX 20–50 INT8**, 8 steps / `CFG=1`): measured `1024x1024` first-image generation **`1.01 s`** (`2.58 s` incl. cold load, `0.10 s/step`), **`6.75 GiB` peak GPU VRAM** (`0.68 GiB` host RAM).
- **`COSMOSS 550W v1.0`** (`cosmoss-550w-v1.0.safetensors`, **12G** on disk, **Universal RTX 20–50 BF16**, 20 steps / `CFG=3`): replaces the 18 GiB 9B text encoder with `COSMOSS-TE 2B` (**`8.3×` faster text encoding**, `0.049 s` vs `0.407 s`), preserving painterly and dark cinematic quality close to official `MOSS-Image-Base`.
- **RTX 50 Blackwell `NVFP4` option** (`180 int8 + 72 nvfp4` P2 8-step DiT + `COSMOSS-TE 2B`): measured warm `1024x1024` **`0.709 s/image`** (7-prompt A/B; **`0.708 s`** across 15-prompt A/B, **`8.53×` faster** than 20-step official) at **`5.64 GiB` peak GPU VRAM** (`14.042 s` load).

> **Why `550A` uses W4A8 instead of W4A4**: the earlier `36 bf16 + 216 convrot_w4a4` Universal INT4 build was withdrawn after live testing revealed high-saturation collage artifacts caused by compound W4A4 numerical collapse (63% of error variance came from unclipped per-row 4-bit activations, plus per-row 4-bit weights on 36 middle attention layers). **`COSMOSS 550A v1.0`** keeps all 42 attention layers in INT8 ConvRot256 and quantizes all 84 FFN linears to **W4A8 `g32` Lloyd-Max MSE** (`+7.6 dB` / `~5.8×` lower MSE than old W4A4 in linear simulation; full INT8 activations), executing natively on `--tier high` (`int8_convrot` / `q8_fp8`) across RTX 20/30/40/50 (`sm_70..sm_120`).

COSMOSS ships both as **single-file All-in-One checkpoints (`cosmoss-aio-v1`)** and as modular flat bundles (`COSMOSS/`) for native C++/CUDA (`mossimage.cpp`), ComfyUI, Apple Silicon MLX, and Intel/AMD OpenVINO.

- **English documentation** is below.
- **[中文说明请跳转到下半部分](#cosmoss中文说明)**.

---

## Key Highlights

- **Drag-and-run single-file checkpoints (`cosmoss-aio-v1`)**: `DiT + TE + VAE decoder + optional DMD8 + tokenizer.json` in one `.safetensors` file — `./moss-infer generate --model cosmoss-550a-v1.0.safetensors --prompt "..." -o out.png`.
- **Measured `1024x1024` speed & memory (Colab G4 `sm_120`, RTX PRO 6000 Blackwell, native C++ `moss-infer`)**:
  - **`COSMOSS 550A v1.0` (Universal W4A8, 5.3G / `5.286 GiB`, `5,675,830,577` B)**: standalone `--model` cold first frame **`1.047 s`** (`load 0.927s`, `encode 0.118s`, `denoise 0.827s`, `decode 0.102s`), warm **`0.866 s`** (`encode 0.050s`, `denoise 0.752s` @ `0.093s/step`, `decode 0.065s`), **`5.37 GiB` peak GPU VRAM** (`arena 5.29 GiB`), **`0.68–0.69 GiB` host RAM** (`sha256: ddd1f5b2995283e83ee94f65a3f7481aa9341454b6d28c185265425346e92316`). Sections (MiB): `dit 3745.34`, `te 1502.51`, `vae_decoder 106.61`, `dmd8_te 39.12`, `dmd8_ds 0.06`, `tokenizer 19.06`.
  - **`COSMOSS 550C v1.0` (Universal INT8, 6.7G)**: cold first frame **`1.01 s`** (`encode 0.12s`, `denoise 0.79s`, `decode 0.10s`; `2.58 s` total w/ load), **`6.75 GiB` peak GPU VRAM** (`denoise` `5.37 GiB`, untiled `decode` `6.68 GiB`), **`0.68 GiB` host RAM**.
  - **`COSMOSS 550W v1.0` (Universal BF16, 12G)**: warm avg **`5.675 s`** (`encode 0.049s` vs official **`0.407s`**, **`8.3×` faster TE**), saves ~17 GiB disk/RAM vs official `MOSS-Image-Base`.
  - **7-prompt `1024x1024` A/B warm avg (loose DiTs vs `550C` AIO)**: **`550A` (`all_ffn_w4a8_g32_lloyd`, `3.658 GiB` DiT)** **`0.861 s`** (`denoise 0.746s`, `5.37 GiB` VRAM, host max `0.70 GiB`, load `0.949s`) vs **`550C` INT8** **`0.837 s`** (`denoise 0.722s`, `6.75 GiB` VRAM, host max `0.70 GiB`, load `0.922s`) vs **`p2_nvfp4` (`3.932 GiB` DiT, RTX 50 only)** **`0.709 s`** (`denoise 0.593s`, `5.64 GiB` VRAM, host max `0.71 GiB`, load `14.042s`).
  - **RTX 50 `NVFP4` P2 DiT (`180 int8 + 72 nvfp4`) + `TE 2B`**: 15-prompt warm avg **`0.708 s`** (`denoise 0.595s`, **`8.53×` faster** than official `6.042 s`), **`5.64 GiB` peak GPU VRAM** (**−49.6%** vs `11.18 GiB` staged official peak).
- **Stronger bilingual compositional prompt following** (counting, color-object binding, spatial placement including anaphoric row order, title banners, and backgrounds):
  - `COSMOSS-TE 2B` (`<1 GiB`) + Stock 20-step DiT: Strict **`80/128 (62.50%)`** vs official `64/128 (50.00%)` (**+16 prompts**), Wild **`11/12 (91.67%, Soft 0.9787)`**.
  - **COSMOSS 8-step P2 NVFP4 Stack** (`COSMOSS-TE 2B` + 8-step P2 DiT, 8 NFE): Strict **`78/128 (60.94%)`** (**+14 prompts**), Soft **`0.9107`**, Placement **`96.09%`**, Color **`84.38%`**, BG **`100.00%`**.
- **Hot-pluggable COSMOSS Concept Cartridges (`cosmoss-cartridge-v1`)**: tens-of-KB `.safetensors` plugins (e.g. `160 KB` Luo Tianyi) injecting rare entities, characters, or styles with zero encoder retraining — compatible across C++ CLI (including single-file `550C`/`550W`), ComfyUI, and MLX.

---

## Architecture

COSMOSS is built from three concrete, verified components:

1. **Interleaved Anti-Causal Lookahead Bridges + 6-Scale Multi-Layer Pyramid Tap + 4-Layer Bidirectional Refinement Head & Role-Conditioned Readout (`COSMOSS-TE 2B`)**
   - Full 24-layer `Qwen/Qwen3.5-2B` backbone with **5 zero-initialized anti-causal lookahead bridges** inserted at full-attention layers `L3, L7, L11, L15, L19` so early entity tokens can attend to later layout and modifier clauses inside the backbone.
   - **6-scale multi-layer pyramid tap** fusing hidden states from `L3, L7, L11, L15, L19`, and final layer `L23`.
   - **4-layer bidirectional refinement head & role-conditioned readout** (explicitly encoding 11 template role IDs: 3 chat prefix tokens, prompt body, and 7 chat suffix tokens) projecting to MOSS-Image's `[S, 4096]` conditioning space.
2. **DiT Velocity-Field Distillation**
   - Distilled directly through the frozen 8-step DMD + boundary-protected quantized DiT velocity field rather than hidden-state regression alone.
   - Paired 128-prompt ablation on identical 2B weights & 8-step P2 DiT: lifts strict compositional accuracy from **`48/128 (37.50%)`** to **`78/128 (60.94%)`** (**`+30` prompts / `+23.44 pp`**, exact McNemar `p = 2.83e-6`) and Soft score from `0.8084` to **`0.9107`** (`+0.1023`, `t = +5.75`, `p = 6.26e-8`).
3. **ConvRot256 Mixed-Precision W4A8/INT8 + CPU-mmap INT8 Embeddings + Boundary-Protected P2 DiT**
   - **COSMOSS-TE 2B**: **`0.98 GiB`** GPU weights in native C++ (`cosmoss-te-2b-w4a8.safetensors`) and **`0.94 GiB`** in PyTorch portable bundles (`0.997+` end-to-end cosine parity vs BF16). The 248,320-token embedding table is quantized to per-group symmetric INT8 (`group=64`) and served via **CPU-mmap** (`0 GiB` GPU VRAM).
   - **Boundary-Protected P2 DiT (`3.3–3.8 GiB`)**: preserves the first 3 and last 3 layers (6 boundary layers total: `layers.0–2` and `layers.39–41`) plus all attention projections (`q, k, v, o`) across all 42 layers in higher precision, compressing only the middle 36-layer FFNs (`layers.3–38`).

---

## Audited Evaluation (128-Prompt Bilingual Compositional Benchmark)

All metrics are reproduced directly from the repository audit files: `audit_v65_prod.json`, `audit_v82_stock20_128.json`, and `audit_v82_prod_p2_128.json` (128 orthogonal factorial prompts — 64 ZH + 64 EN — testing counting, color-object binding, spatial placement, banners, and backgrounds, plus 12 open-world wild prompts).

| Configuration | GPU VRAM | Steps / NFE | Strict (`/128`) | ZH Strict | EN Strict | Soft | Count | Color | Placement | Banner | BG | Wild (`/12`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `MOSS-Image-Base` (9B + BF16 DiT) | `~28.5 GiB` | 20 / 40 | `64/128 (50.00%)` | `43.75%` | `56.25%` | `0.8736` | `53.91%` | `81.25%` | `89.84%` | `100.00%` | `100.00%` | `10/12 (83.33%, 0.9568)` |
| `COSMOSS-TE 2B` + Stock 20-step DiT | `<1 GiB` (TE) | 20 / 40 | **`80/128 (62.50%)`** | **`60.94%`** | **`64.06%`** | `0.8955` | `64.84%` | `75.00%` | `93.75%` | `100.00%` | `100.00%` | **`11/12 (91.67%, 0.9787)`** |
| **COSMOSS 8-step P2 NVFP4 Stack** (RTX 50, TE + 8-step P2 DiT) | **`~5.1 GiB` (`5.64 GiB` peak @1024²)** | **8 / 8** | **`78/128 (60.94%)`** | `57.81%` | **`64.06%`** | **`0.9107`** | `64.84%` | **`84.38%`** | **`96.09%`** | `98.44%` | **`100.00%`** | `7/12 (58.33%, 0.8689)` |
| Ablation: No Velocity-Field Calibration (same 2B + 8-step P2 NVFP4 DiT) | `5.64 GiB` peak | 8 / 8 | `48/128 (37.50%)` | `45.31%` | `29.69%` | `0.8084` | `38.28%` | `78.91%` | `83.59%` | `98.44%` | `100.00%` | `9/12 (75.00%, 0.8723)` |

*Notes*:
- The **`+14` to `+16` prompt gain** measures **bilingual compositional prompt following** specifically (counting, color binding, spatial placement, banners, backgrounds), not open-ended aesthetic preference or encyclopedic recall.
- Raw audit JSONs record `int4_gb: 1.429` because the PyTorch eval total includes the CPU-mmap INT8 embedding table (`~500 MiB` / `0.488 GiB`); resident GPU weights are `0.94 GiB` (PyTorch) and `0.98 GiB` (native C++).
- In `audit_v82_prod_p2_128.json`, the velocity-field calibration ablation (`48/128 -> 78/128`) is strictly paired on identical seeds (exact McNemar `p = 2.83e-6`, EN Strict `+34.38 pp`, `p = 2.74e-5`, anaphoric `rows` placement `+20.31 pp`, `p = 9.77e-4`). Across baseline runs, official 9B scores `10–11/12` on Wild (`10/12, Soft 0.9568` in `audit_v65_prod.json`).

---

## Bundle Layout (`COSMOSS/`)

```text
COSMOSS/
├── cosmoss.json                              # format: "cosmoss-bundle-v1"
├── tokenizer.json                            # Qwen3.5 tokenizer
├── vae.safetensors                           # FLUX.2 VAE
├── cosmoss-te-2b-w4a8.safetensors            # COSMOSS-TE 2B (0.98 GiB GPU + CPU-mmap INT8 embed)
├── cosmoss-dit-8step-rtx50-nvfp4.safetensors # RTX 50 Blackwell 8-step P2 DiT (~3.8 GiB)
├── cosmoss-dit-8step-int8.safetensors        # Universal RTX 20–50 8-step INT8 DiT (~5.1 GiB, used in 550C)
├── cosmoss-dit-base-int8.safetensors         # 20-step base INT8 DiT for img2img/inpaint/hires/edit (optional)
├── time_embedding.safetensors                # FP32 DMD8 time embedding
├── dataspace.safetensors                     # 8-step DataSpace schedule (txt2img only)
└── cartridges/                               # Hot-pluggable Concept Cartridges
```

---

## Quickstart

### 1. Native C++/CUDA — Single-File AIO (`cosmoss-aio-v1`, recommended)

```bash
# Universal W4A8 8-step (5.3G, RTX 20–50, 6–8 GB+ VRAM; auto-selects --tier high / int8_convrot / q8_fp8)
./moss-infer generate --model ./cosmoss-550a-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550a.png

# Universal INT8 8-step (6.7G, RTX 20–50, 8 GB+ resident; --mode min_memory for 6 GB)
./moss-infer generate --model ./cosmoss-550c-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550c.png

# Universal BF16 20-step (12G, RTX 20–50, painterly/cinematic fidelity matching 9B)
./moss-infer generate --model ./cosmoss-550w-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "A red ceramic mug on the left of a blue glass vase on a dark wooden table." \
  -o out_550w.png
```

Pack your own single-file checkpoints from loose components with `tools/seft_comb_deploy/pack_cosmoss_aio.py --preset 550a`, `--preset 550c --tier high`, or `--preset 550w`. Modular folder bundles (`./moss-infer generate --model ./COSMOSS ...`) remain fully supported.

> **No LoRA double-application**: Pre-baked `cosmoss-dit-8step-*.safetensors` files carry `baked_dmd_lora: "true"` / `mossinfer_baked_dmd: "true"` metadata (`cosmoss.json` also sets `dmd8.baked_lora: true`). Passing `--distill` manually skips `lora.safetensors` automatically with a notice to `stderr`.

### 2. img2img / Inpainting / Hires / ControlNet / Editing

The 8-step `dataspace` schedule is **txt2img-only**. When `--init-image`, `--mask`, `--hires`, or `--reference` is passed, `cosmoss.json` automatically switches to `cosmoss-dit-base-*` (`20` steps, `CFG=3.0`).

```bash
./moss-infer generate --model ./COSMOSS \
  --init-image ./input.png --mask ./mask.png --strength 0.85 \
  --prompt "a blue glass vase filled with sunflowers" -o inpaint.png
```

### 3. Concept Cartridges (Hot-Plug Knowledge)

```bash
# Runtime hot-plug (repeatable; bare names resolve under COSMOSS/cartridges/)
./moss-infer generate --model ./COSMOSS \
  --cartridge ./COSMOSS/cartridges/char.safetensors --cartridge-scale 1.0 \
  --prompt "char standing in a sunlit courtyard" -o char.png
```

Create, optimize, merge, or inspect `cosmoss-cartridge-v1` files with `tools/seft_comb_deploy/cosmoss_cartridge.py` (`extract-teacher`, `optimize`, `merge`, `inspect`).

### 4. ComfyUI, Apple Silicon MLX & OpenVINO

- **ComfyUI** (`tools/comfyui_moss_v82/`): zero `transformers` dependency. Nodes under `COSMOSS`: `COSMOSS Loader (<1 GiB)`, `COSMOSS Apply Cartridge`, `COSMOSS Text Encode`, `COSMOSS Save Conditioning`, plus ready-made workflows under `workflows/` (`cosmoss_8step_txt2img.json`, `cosmoss_img2img_inpaint.json`).
- **Apple Silicon MLX**: `export_dit_mlx.py` (`~4.01 GiB` P2 DiT) + `mlx_generate.py` end-to-end 8-step Metal inference. Note: `mlx_generate.py` has no `--cartridge` CLI flag; use `tools/seft_comb_deploy/mlx_encoder.py` (`encode(..., cartridges=...)` / `encode_pair(..., cartridges=...)`) or `moss_lite_gen.py --te-bundle <mlx_dir> --cartridge ...` for shared `cosmoss-cartridge-v1` support.
- **Intel/AMD OpenVINO**: `export_portable.py --format openvino` (`openvino:CPU` / `openvino:GPU`) and `moss_lite_gen.py` launcher (supports `concept_out` and `concept_tokens` cartridges; `concept_mid` requires PyTorch, MLX, or native C++ `moss-infer`).

---

## Limitations & Responsible Use

- **Old Universal W4A4 (`36 bf16 + 216 int4_convrot256`) withdrawn**: live testing on Blackwell `sm_120` produced severe high-saturation painterly/collage artifacts due to compound W4A4 collapse (unclipped per-row A4 activations + per-row 4-bit weights on attention). It has been replaced by **Universal W4A8 (`COSMOSS 550A v1.0`, `5.3G`, `--tier high`)**, which retains all 42 attention layers in INT8 ConvRot256 and quantizes all 84 FFN linears to W4A8 `g32` Lloyd-Max MSE with full INT8 activations.
- **8-step anime/illustration style trade-off**: across a 15-prompt `1024x1024` anime A/B/C comparison (`bench_anime_ab.py`), the 8-step DMD stack excelled on speed (`8.53×`) and crisp Chinese signage/mecha structure, while rendering slightly brighter/flatter cel-shading than 20-step `CFG=3` and showing an occasional rounded frame border (`04_guofeng_xianxia`). Prefer **`COSMOSS 550W v1.0`** for thick painterly or dark cinematic scenes.
- **Long-tail encyclopedic entities**: Because `COSMOSS-TE 2B` has fewer parameters than the 9B teacher, ultra-rare encyclopedic objects, niche historical artifacts, or uncommon proper nouns may be confused or simplified. Use **COSMOSS Concept Cartridges** (extracted in seconds from the 9B teacher or optimized from a few examples) or pair with the 20-step `cosmoss-dit-base-*` fallback to close this gap.
- **8-step Wild trade-off**: On the 12-prompt open-world Wild subset, the 8-step P2 stack scored `7/12 (58.33%, Soft 0.8689)` compared to `11/12 (91.67%, Soft 0.9787)` for `COSMOSS-TE 2B` + Stock 20-step DiT and `10/12 (83.33%, Soft 0.9568)` for official 9B. Prefer the 20-step base DiT for demanding open-world prompts and editing workflows.
- **8-step `dataspace` scope**: Intended for txt2img only; img2img, inpainting, hires fix, ControlNet, and reference editing require a 20-step `cosmoss-dit-base-*` file.
- **Responsible use**: Users are responsible for complying with applicable laws and upstream model terms. Do not use this model to generate unlawful, non-consensual, defamatory, or deceptive content.

---

## Attribution & License

Released under **Apache-2.0** (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`). Built upon:

- **`mossimage.cpp` / MossInfer** (Apache-2.0)
- **[`OpenMOSS-Team/MOSS-Image-Base`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)** (Apache-2.0)
- **[`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B)** (Apache-2.0)
- **[`lodestones/MOSS-Image-Base-8-steps-dmd`](https://huggingface.co/lodestones/MOSS-Image-Base-8-steps-dmd)**

---

# COSMOSS（中文说明）

**单文件 `.safetensors` 即拖即跑，零 Python 依赖，以 `<1 GiB` GPU 权重的 `COSMOSS-TE 2B` 替代 18 GiB 的 9B 文本编码器。**

- **`COSMOSS 550A v1.0`**（`cosmoss-550a-v1.0.safetensors`，磁盘 **5.3G** / **`5.286 GiB`**，**全系 RTX 20–50 通用 W4A8**，8 步 / `CFG=1`，`--tier high`）：`168 int8_convrot256`（全部 42 层注意力 `qkv`/`o`）+ `84 w4a8_convrot256_g32`（全部 FFN 4-bit 反对称 Lloyd-Max MSE，运行时经 `decode_grouped_int8` 解码至 INT8 Tensor Core）。Colab G4 `1024x1024` 单文件直跑实测冷态首帧 **`1.047s`**（加载 `0.927s`），热态 **`0.866s`**（去噪 `0.752s` / `0.093s/step`），GPU 峰值 **`5.37 GiB`**（`arena 5.29 GiB`），CPU 内存峰值 **`0.68–0.69 GiB`**（`sha256: ddd1f5b2...e92316`）。
- **`COSMOSS 550C v1.0`**（`cosmoss-550c-v1.0.safetensors`，磁盘 **6.7G**，**全系 RTX 20–50 通用 INT8**，8 步 / `CFG=1`）：Colab G4 `1024x1024` 实测首帧生成 **`1.01s`**（含冷启动加载 **`2.58s`**，`0.10 s/step`），GPU 峰值 **`6.75 GiB`**（`denoise` 阶段 `5.37 GiB`，untiled `decode` `6.68 GiB`），CPU 内存峰值 **`0.68 GiB`**。
- **`COSMOSS 550W v1.0`**（`cosmoss-550w-v1.0.safetensors`，磁盘 **12G**，**全系 RTX 20–50 通用 BF16**，20 步 / `CFG=3`）：文本编码 **`0.049s` vs 官方 `0.407s`（提速 8.3×）**，厚涂与暗调电影光影对齐原版 9B。
- **RTX 50 Blackwell `NVFP4` 档**（`180 int8 + 72 nvfp4` P2 8 步 DiT + `TE 2B`）：15 图二次元 A/B 实测热态 **`0.708s/张`（提速 `8.53×`）**、GPU 峰值 **`5.64 GiB`（−49.6%）**。

> **W4A4 替代说明**：此前 `36 bf16 + 216 int4_convrot256` 的 Universal W4A4 版因复合量化坍缩（未裁剪按行 4-bit 激活占 63% 误差方差，叠加中段 36 层注意力按行 4-bit 权重）产生高饱和拼贴伪影，已由 **Universal W4A8（`550A`，`5.3G`）** 正式替代。

## 核心亮点与真实技术路线

1. **交错式反因果前瞻桥接 + 6 尺度多层金字塔 + 4 层双向精炼头与角色条件读出**
   - 在完整的 24 层 `Qwen/Qwen3.5-2B` 主干 `L3, L7, L11, L15, L19` 处插入 5 座零初始化反因果前瞻桥；融合 `L3, L7, L11, L15, L19` 与顶层 `L23` 共 6 尺度特征；经 4 层双向精炼头与 11 类模板角色读出映射至 `[S, 4096]`。
2. **DiT 速度场蒸馏**
   - 直接通过冻结的 8 步 DMD 与边界保护量化 DiT 对齐速度场；同配置 128 题配对消融中 Strict 从 **`48/128 (37.50%)`** 跃升至 **`78/128 (60.94%)`**（**`+30` 题 / `+23.44 pp`**，精确 McNemar `p = 2.83e-6`），Soft 从 `0.8084` 升至 **`0.9107`**（`p = 6.26e-8`）。
3. **ConvRot256 W4A8/INT8 混合精度 + CPU-mmap INT8 词表 + 边界保护 P2 DiT**
   - `COSMOSS-TE 2B` GPU 权重仅 **`0.98 GiB`（C++）/ `0.94 GiB`（PyTorch）**（相对 BF16 端到端余弦相似度 **`0.997+`**），词表采用按组 INT8 CPU-mmap（0 GiB GPU 显存）。
   - P2 DiT（`3.3–3.8 GiB`）完整保留首尾各 3 层（共 6 个边界层，`layers.0–2` 与 `layers.39–41`）及全层注意力投影（`q/k/v/o`），仅压缩中段 36 层 FFN。

## 128 题已审计基准（`audit_v65_prod.json` / `audit_v82_stock20_128.json` / `audit_v82_prod_p2_128.json`）

| 配置 | GPU 显存 | 步数 / NFE | Strict (`/128`) | ZH Strict | EN Strict | Soft | Placement | Color | BG | Wild (`/12`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方 `MOSS-Image-Base`（9B + BF16 DiT） | `~28.5 GiB` | 20 / 40 | `64/128 (50.00%)` | `43.75%` | `56.25%` | `0.8736` | `89.84%` | `81.25%` | `100.00%` | `10/12 (83.33%, 0.9568)` |
| `COSMOSS-TE 2B` + 官方 20 步 DiT | `<1 GiB` (TE) | 20 / 40 | **`80/128 (62.50%)`** | **`60.94%`** | **`64.06%`** | `0.8955` | `93.75%` | `75.00%` | `100.00%` | **`11/12 (91.67%, 0.9787)`** |
| **COSMOSS 8 步 P2 NVFP4 栈**（RTX 50，TE + 8 步 P2 DiT） | **`5.64 GiB` 峰值（@1024²）** | **8 / 8** | **`78/128 (60.94%)`** | `57.81%` | **`64.06%`** | **`0.9107`** | **`96.09%`** | **`84.38%`** | **`100.00%`** | `7/12 (58.33%, 0.8689)` |
| 消融：无速度场蒸馏（同 2B + 8 步 P2 NVFP4 DiT） | `5.64 GiB` 峰值 | 8 / 8 | `48/128 (37.50%)` | `45.31%` | `29.69%` | `0.8084` | `83.59%` | `78.91%` | `100.00%` | `9/12 (75.00%, 0.8723)` |

*诚实边界说明*：提升范围为**中英双语组合指令遵循**（计数、颜色绑定、空间位置、横幅、背景）。2B 主干在极冷门长尾百科实体上存在参数量局限，且 8 步 P2 极速栈在 12 题开放域 Wild 集上为 `7/12 (58.33%, Soft 0.8689)`；可通过自动切换 20 步 `cosmoss-dit-base-*` 或热插拔 **COSMOSS Concept Cartridges（`cosmoss-cartridge-v1`）** 补全知识。

## 快速开始

```bash
# 单文件即拖即跑：COSMOSS 550A v1.0（Universal W4A8，5.3G，8 步，全系 RTX 20–50，自动 --tier high）
./moss-infer generate --model ./cosmoss-550a-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550a.png

# 单文件即拖即跑：COSMOSS 550C v1.0（Universal INT8，6.7G，8 步，8 GB+ 原生常驻）
./moss-infer generate --model ./cosmoss-550c-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550c.png

# 单文件画质旗舰：COSMOSS 550W v1.0（Universal BF16，12G，20 步）
./moss-infer generate --model ./cosmoss-550w-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶，放在深色木桌上" \
  -o out_550w.png

# 挂载概念卡带补全特定实体/角色（可多次重复串联）
./moss-infer generate --model ./cosmoss-550c-v1.0.safetensors \
  --cartridge ./cartridges/luo_tianyi.safetensors --cartridge-scale 0.75 \
  --prompt "半身像，少女穿着水蓝色浴衣站在夏日祭典的河边" -o lty.png
```

- **预烘焙 DMD8 防重复叠加 LoRA**：`cosmoss-dit-8step-*.safetensors` 自动跳过 `lora.safetensors`。
- **图生图 / 局部重绘 / 高清修复 / 编辑**：8 步 `dataspace` 仅限文生图；传入 `--init-image` / `--mask` / `--hires` / `--reference` 时自动切换至 20 步 `cosmoss-dit-base-*`。
- 完整部署、4–6 GB 流式加载、ComfyUI、MLX、OpenVINO 与 GitHub Actions 构建说明见 [`README_DEPLOY.md`](README_DEPLOY.md)。

## 开源协议与致谢

本项目采用 **Apache-2.0** 协议（见 `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`），基于 `mossimage.cpp`、`OpenMOSS-Team/MOSS-Image-Base`、`Qwen/Qwen3.5-2B` 与 `lodestones/MOSS-Image-Base-8-steps-dmd` 构建。
