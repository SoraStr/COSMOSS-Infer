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

**Run MOSS-Image in `~4.6–5.1 GiB` GPU VRAM (`82%` smaller than the `~28.5 GiB` BF16 baseline) with `+14` to `+16` higher strict bilingual compositional prompt following.**

COSMOSS combines a `<1 GiB` distilled bilingual text encoder (**COSMOSS-TE 2B**) with a **boundary-protected mixed-precision 8-step DMD DiT** (`3.3–3.8 GiB`), shipped as a single flat, shell-free folder (`COSMOSS/`) for native C++/CUDA (`mossimage.cpp`), ComfyUI, Apple Silicon MLX, and Intel/AMD OpenVINO.

- **English documentation** is below.
- **[中文说明请跳转到下半部分](#cosmoss中文说明)**.

---

## Key Highlights

- **`~4.6–5.1 GiB` peak GPU VRAM** (down from `~28.5 GiB` for official `18 GiB` Qwen3.5-9B + `10.5 GiB` BF16 DiT). Fits resident on 8 GB GPUs and streams cleanly on 4–6 GB GPUs (`<350 MiB` TE workspace).
- **`~0.5 s/image` at 8 steps (8 NFE)** on RTX 50 / Blackwell (`4.55×` faster than 20-step / 40-NFE base generation).
- **Stronger bilingual compositional prompt following** (counting, color-object binding, spatial placement including anaphoric row order, title banners, and backgrounds):
  - `COSMOSS-TE 2B` (`<1 GiB`) + Stock 20-step DiT: Strict **`80/128 (62.50%)`** vs official `64/128 (50.00%)` (**+16 prompts**), Wild **`11/12 (91.67%, Soft 0.9787)`**.
  - **COSMOSS Full 5 GiB Stack** (`COSMOSS-TE 2B` + 8-step P2 DiT, 8 NFE): Strict **`78/128 (60.94%)`** (**+14 prompts**), Soft **`0.9107`**, Placement **`96.09%`**, Color **`84.38%`**, BG **`100.00%`**.
- **Hot-pluggable COSMOSS Concept Cartridges (`cosmoss-cartridge-v1`)**: tens-of-KB `.safetensors` plugins injecting missing rare entities, characters, or styles with zero encoder retraining — compatible across C++ CLI, ComfyUI, and MLX.
- **Turnkey single-folder UX**: `./moss-infer generate --model ./COSMOSS --prompt "..." -o out.png` — auto-selects hardware-optimal DiT precision, baked DMD8 schedule, and base 20-step fallback for img2img/inpaint/hires/edit.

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
| **COSMOSS Full 5 GiB Stack** (TE + 8-step P2 DiT) | **`~4.6–5.1 GiB`** | **8 / 8** | **`78/128 (60.94%)`** | `57.81%` | **`64.06%`** | **`0.9107`** | `64.84%` | **`84.38%`** | **`96.09%`** | `98.44%` | **`100.00%`** | `7/12 (58.33%, 0.8689)` |
| Ablation: No Velocity-Field Calibration (same 2B + 8-step P2 DiT) | `~4.6–5.1 GiB` | 8 / 8 | `48/128 (37.50%)` | `45.31%` | `29.69%` | `0.8084` | `38.28%` | `78.91%` | `83.59%` | `98.44%` | `100.00%` | `9/12 (75.00%, 0.8723)` |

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
├── cosmoss-dit-8step-int4.safetensors        # Universal RTX 20–50 8-step P2 DiT (~3.3 GiB)
├── cosmoss-dit-8step-int8.safetensors        # Lossless 8-step INT8 DiT (~4.9 GiB, optional)
├── cosmoss-dit-base-int4.safetensors         # 20-step base DiT for img2img/inpaint/hires/edit (optional)
├── time_embedding.safetensors                # FP32 DMD8 time embedding
├── dataspace.safetensors                     # 8-step DataSpace schedule (txt2img only)
└── cartridges/                               # Hot-pluggable Concept Cartridges
```

---

## Quickstart

### 1. Native C++/CUDA (`mossimage.cpp`, zero Python)

```bash
# Auto-selects optimal DiT, baked DMD8 schedule, and tier (omit --model if ./cosmoss.json is in cwd)
./moss-infer generate --model ./COSMOSS \
  --prompt "A red ceramic mug on the left of a blue glass vase on a dark wooden table." \
  -o out.png

# 4–6 GB GPUs (streaming DiT + <350 MiB TE workspace)
./moss-infer generate --model ./COSMOSS --mode min_memory --vram-budget 5.0 \
  --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶" -o lowvram.png
```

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

**仅需 `~4.6–5.1 GiB` GPU 显存（较官方 `~28.5 GiB` 全精度栈下降 `82%`），中英双语组合指令遵循较官方 9B 提升 `+14` 至 `+16` 题。**

COSMOSS 将 `<1 GiB` 蒸馏双语文本编码器（**COSMOSS-TE 2B**）与**边界保护混合精度 8 步 DMD DiT**（`3.3–3.8 GiB`）整合为单一扁平目录（`COSMOSS/`），原生支持 C++/CUDA（`mossimage.cpp`）、ComfyUI、Apple Silicon MLX 与 Intel/AMD OpenVINO。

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
| **COSMOSS 完整 5 GiB 栈**（TE + 8 步 P2 DiT） | **`~4.6–5.1 GiB`** | **8 / 8** | **`78/128 (60.94%)`** | `57.81%` | **`64.06%`** | **`0.9107`** | **`96.09%`** | **`84.38%`** | **`100.00%`** | `7/12 (58.33%, 0.8689)` |
| 消融：无速度场蒸馏（同 2B + 8 步 P2 DiT） | `~4.6–5.1 GiB` | 8 / 8 | `48/128 (37.50%)` | `45.31%` | `29.69%` | `0.8084` | `83.59%` | `78.91%` | `100.00%` | `9/12 (75.00%, 0.8723)` |

*诚实边界说明*：提升范围为**中英双语组合指令遵循**（计数、颜色绑定、空间位置、横幅、背景）。2B 主干在极冷门长尾百科实体上存在参数量局限，且 8 步 P2 极速栈在 12 题开放域 Wild 集上为 `7/12 (58.33%, Soft 0.8689)`；可通过自动切换 20 步 `cosmoss-dit-base-*` 或热插拔 **COSMOSS Concept Cartridges（`cosmoss-cartridge-v1`）** 补全知识。

## 快速开始

```bash
# 单目录零 Python 一键出图（RTX 50 约 0.5 s/张；当前目录含 cosmoss.json 时可省略 --model）
./moss-infer generate --model ./COSMOSS \
  --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶，放在深色木桌上" \
  -o out.png

# 挂载概念卡带补全特定实体/角色（可多次重复串联）
./moss-infer generate --model ./COSMOSS \
  --cartridge ./COSMOSS/cartridges/char.safetensors --cartridge-scale 1.0 \
  --prompt "char standing in a rainy street" -o char.png
```

- **预烘焙 DMD8 防重复叠加 LoRA**：`cosmoss-dit-8step-*.safetensors` 自动跳过 `lora.safetensors`。
- **图生图 / 局部重绘 / 高清修复 / 编辑**：8 步 `dataspace` 仅限文生图；传入 `--init-image` / `--mask` / `--hires` / `--reference` 时自动切换至 20 步 `cosmoss-dit-base-*`。
- 完整部署、4–6 GB 流式加载、ComfyUI、MLX、OpenVINO 与 GitHub Actions 构建说明见 [`README_DEPLOY.md`](README_DEPLOY.md)。

## 开源协议与致谢

本项目采用 **Apache-2.0** 协议（见 `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`），基于 `mossimage.cpp`、`OpenMOSS-Team/MOSS-Image-Base`、`Qwen/Qwen3.5-2B` 与 `lodestones/MOSS-Image-Base-8-steps-dmd` 构建。
