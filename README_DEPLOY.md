# COSMOSS (`COSMOSS-Image`) 部署与使用指南

本指南面向终端用户与开发者，说明如何部署和使用 **COSMOSS** 全栈轻量化生图系统：**COSMOSS-TE 2B（`<1 GiB` GPU 显存文本编码器）** + **8 步 DMD DiT（Universal W4A8 `550A` / Universal INT8 `550C` / RTX 50 `NVFP4`）或官方 20 步 BF16 DiT（`550W`）**。

> **实测对比官方 `MOSS-Image-Base`（`18 GiB` Qwen3.5-9B + `10.5 GiB` BF16 DiT，20 步 / `CFG=3`）**：
> - **`COSMOSS 550A v1.0`（Universal W4A8 单文件 `5.3G` / `5.286 GiB`，8 步 / `CFG=1`，全系 RTX 20–50，自动 `--tier high`）**：`5,675,830,577` 字节（`dit 3745.34 MiB`, `te 1502.51 MiB`, `vae_decoder 106.61 MiB`, `dmd8_te 39.12 MiB`, `dmd8_ds 0.06 MiB`, `tokenizer 19.06 MiB`），`168 int8_convrot256`（全部 42 层注意力 `qkv`/`o`）+ `84 w4a8_convrot256_g32`（全部 FFN，4-bit 反对称 Lloyd-Max MSE）。Colab G4 `1024x1024` 单文件直跑实测冷态首帧 **`1.047 s`**（`load 0.927s`, `encode 0.118s`, `denoise 0.827s`, `decode 0.102s`），热态 **`0.866 s`**（`encode 0.050s`, `denoise 0.752s` @ `0.093 s/step`, `decode 0.065s`），GPU 峰值 **`5.37 GiB`**（`arena high-water 5.29 GiB`），CPU 内存峰值 **`0.68–0.69 GiB`**（7 图 A/B 热态均 **`0.861s`** / 去噪 **`0.746s`** / CPU max **`0.70 GiB`**）。`sha256: ddd1f5b2995283e83ee94f65a3f7481aa9341454b6d28c185265425346e92316`。
> - **`COSMOSS 550C v1.0`（Universal INT8 单文件 `6.7G`，8 步 / `CFG=1`，全系 RTX 20–50）**：Colab G4 `1024x1024` 实测首帧 **`1.01 s`**（`encode 0.12s` + `denoise 0.79s` @ `0.10 s/step` + `decode 0.10s`，含加载 **`2.58 s`**），GPU 峰值 **`6.75 GiB`**（`arena high-water 6.68 GiB`；`denoise` 仅 `5.37 GiB`，untiled `decode` `6.68 GiB`），CPU 内存峰值 **`0.68 GiB`**（7 图 A/B 热态均 **`0.837s`** / 去噪 **`0.722s`** / CPU max **`0.70 GiB`** / 加载 `0.922s`）。
> - **`COSMOSS 550W v1.0`（Universal BF16 单文件 `12G`，20 步 / `CFG=3`，全系 RTX 20–50）**：15 图二次元 A/B 实测文本编码 **`0.049 s` vs 官方 `0.407 s`（提速 `8.3×`）**，单图热态 `5.675 s` vs `6.042 s`，厚涂与暗调光影对齐原版 9B。
> - **RTX 50 Blackwell `NVFP4` 档（`180 int8 + 72 nvfp4` P2 8 步 DiT + `TE 2B`）**：7 图 A/B 热态 **`0.709 s/张`**（去噪 `0.593s`，加载 `14.042s`，CPU max `0.71 GiB`；15 图二次元 A/B **`0.708 s/张`** / `8.53×`），GPU 峰值 **`5.64 GiB`（−49.6%）**。
> - **W4A4 撤回与替代说明**：此前 `36 bf16 + 216 int4_convrot256` 的 Universal W4A4 版因复合 W4A4 数值坍缩（按行未裁剪 4-bit 激活占 63% 误差方差，叠加注意力 4-bit 权重）出现高饱和拼贴伪影，已由 **Universal W4A8（`COSMOSS 550A v1.0`，`5.3G`，全 INT8 激活 + 全注意力 INT8，运行于 `--tier high` / `int8_convrot` / `q8_fp8`）** 正式替代。
> - **双语组合指令遵循（128 题全量盲测）**：
>   - `COSMOSS-TE 2B` + 官方 20 步 DiT：Strict **`80/128 (62.50%)`**（较官方 `64/128 (50.00%)` 高出 **+16 题**），Wild **`11/12 (91.67%, Soft 0.9787)`**。
>   - `COSMOSS-TE 2B` + 8 步 P2 NVFP4 DiT：Strict **`78/128 (60.94%)`**（较官方高出 **+14 题**），Soft **`0.9107`**，空间定位 **`96.09%`**，颜色绑定 **`84.38%`**，背景 **`100.00%`**。

---

## 一、技术架构与实测成绩

### 1.1 三大核心技术

1. **交错式反因果前瞻桥接 + 6 尺度多层金字塔 + 4 层双向精炼头**
   - 基于完整的 24 层 **`Qwen/Qwen3.5-2B`** 主干网络，在内部 5 个全注意力层（`L3, L7, L11, L15, L19`）插入 **5 座零初始化反因果前瞻桥（Interleaved Anti-Causal Lookahead Bridges）**，让早期实体 token 在主干内部即可看到后续布局与修饰语；
   - 通过 **6 尺度多层金字塔提取（Multi-Layer Pyramid Tap）** 融合 `L3, L7, L11, L15, L19` 与顶层 `L23` 隐藏状态；
   - 经 **4 层双向精炼头与角色条件读出（Role-Conditioned Readout）**（区分 3 个对话前缀 token、正文与 7 个对话后缀 token）输出 `[S, 4096]` 条件特征。
2. **DiT 速度场蒸馏（DiT Velocity-Field Distillation）**
   - 直接通过冻结的 8 步 DMD 与边界保护量化 DiT 对齐去噪速度场，而非仅做隐向量 MSE 回归。
   - 在完全相同的 2B 编码器与 8 步 P2 DiT 上，128 题配对消融验证将 Strict 从 **`48/128 (37.50%)`** 提升至 **`78/128 (60.94%)`**（**+30 题 / +23.44 pp**，精确 McNemar `p = 2.83e-6`），Soft 从 `0.8084` 升至 **`0.9107`**（`+0.1023`，`t = +5.75`，`p = 6.26e-8`）。
3. **ConvRot256 W4A8/INT8 混合精度 + CPU-mmap INT8 词表 + 边界保护 P2 DiT**
   - **COSMOSS-TE 2B**：GPU 权重仅 **`0.98 GiB`（原生 C++）/ `0.94 GiB`（PyTorch）**，端到端输出相对 BF16 余弦相似度 **`0.997+`**；248,320 词表采用按组对称 INT8（`group=64`）并置于 **CPU-mmap**，**0 GiB** GPU 显存占用。
   - **边界保护 P2 DiT（`3.3–3.8 GiB`）**：完整保护首尾各 3 层（共 **6 个边界层**，`layers.0–2` 与 `layers.39–41`）以及全部 42 层的注意力投影（`q / k / v / o`），仅将中段 36 层（`layers.3–38`）的 FFN 压缩至 4-bit（RTX 50 NVFP4 或通用 INT4 ConvRot / MLX Hadamard-256 4-bit）。

### 1.2 128 题中英双语组合指令遵循基准

数据均来自仓库内已审计评估文件：[`audit_v65_prod.json`](reports/seft_comb_overnight/audit_v65_prod.json)、[`audit_v82_stock20_128.json`](reports/seft_comb_overnight/audit_v82_stock20_128.json)、[`audit_v82_prod_p2_128.json`](reports/seft_comb_overnight/audit_v82_prod_p2_128.json)。

| 配置 | GPU 显存 | 步数 / NFE | Strict (`/128`) | ZH Strict | EN Strict | Soft | Count | Color | Placement | Banner | BG | Wild (`/12`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方 `MOSS-Image-Base`（9B + BF16 DiT） | `~28.5 GiB` | 20 / 40 | `64/128 (50.00%)` | `43.75%` | `56.25%` | `0.8736` | `53.91%` | `81.25%` | `89.84%` | `100.00%` | `100.00%` | `10/12 (83.33%, 0.9568)` |
| `COSMOSS-TE 2B` + 官方 20 步 DiT | `<1 GiB` (TE) | 20 / 40 | **`80/128 (62.50%)`** | **`60.94%`** | **`64.06%`** | `0.8955` | `64.84%` | `75.00%` | `93.75%` | `100.00%` | `100.00%` | **`11/12 (91.67%, 0.9787)`** |
| **COSMOSS 8 步 P2 NVFP4 栈**（RTX 50，TE + 8 步 P2 DiT） | **`5.64 GiB` 峰值（@1024²）** | **8 / 8** | **`78/128 (60.94%)`** | `57.81%` | **`64.06%`** | **`0.9107`** | `64.84%` | **`84.38%`** | **`96.09%`** | `98.44%` | **`100.00%`** | `7/12 (58.33%, 0.8689)` |
| 消融：无速度场蒸馏（同 2B + 8 步 P2 NVFP4 DiT） | `5.64 GiB` 峰值 | 8 / 8 | `48/128 (37.50%)` | `45.31%` | `29.69%` | `0.8084` | `38.28%` | `78.91%` | `83.59%` | `98.44%` | `100.00%` | `9/12 (75.00%, 0.8723)` |

> **说明与已知边界（诚实披露）**：
> - 上述 `+14` 至 `+16` 题的提升严格衡量 **中英双语组合指令遵循（Bilingual Compositional Prompt Following）**：计数、颜色-物体绑定、空间方位（含“先提到的一组在上”等指代排序）、标题横幅与背景约束。
> - 评估 JSON 中的 `int4_gb: 1.429` 包含 CPU-mmap INT8 词表（`~500 MiB` / `0.488 GiB`）；实际驻留 GPU 权重为 `0.94 GiB`（PyTorch）/ `0.98 GiB`（原生 C++）。
> - 在 `audit_v65_prod.json` 跨版本参照中，官方 9B 基线的 Wild 表现为 `10/12 (83.33%)`（历史多轮为 `10–11/12`）；`COSMOSS-TE 2B` + 20 步 DiT 保持 `11/12 (91.67%, Soft 0.9787)`，而 8 步 P2 极速栈在 12 题开放域 Wild 集上降至 `7/12 (58.33%, Soft 0.8689)`。
> - **核心限制**：2B 主干的参数化百科知识小于 9B 模型，面对**极冷门长尾百科实体**（如罕见历史器具、小众动植物/物种）或极高复杂度开放域长句时可能出现实体混淆。推荐通过以下两种方式解决：
>   1. 需要高保真开放域/编辑能力时，自动切换至 20 步 `cosmoss-dit-base-*`；
>   2. 针对特定实体、品牌或角色，热插拔轻量级 **COSMOSS Concept Cartridges（概念卡带，几十 KB）** 精确补全缺失知识。

---

## 二、按硬件选择部署方案

| 你的硬件 | 推荐产品 / 权重 | 磁盘体积 | 推荐运行方式 | 实测 / 预估 GPU 峰值 |
| :--- | :--- | :---: | :--- | :---: |
| **RTX 20 / 30 / 40 / 50（≥ 6–8 GB，轻量主推）** | **`cosmoss-550a-v1.0.safetensors`**（Universal W4A8，8 步） | **5.3G** | **方式 A：单文件 `cosmoss-aio-v1`** | **`5.37 GiB`（实测，`--tier high`）** |
| **RTX 20 / 30 / 40 / 50（≥ 8 GB，INT8 全量）** | **`cosmoss-550c-v1.0.safetensors`**（Universal INT8，8 步） | **6.7G** | **方式 A：单文件 `cosmoss-aio-v1`** | **`6.75 GiB`（实测）** |
| **全系 N 卡（≥ 12 GB，画质旗舰）** | **`cosmoss-550w-v1.0.safetensors`**（Universal BF16，20 步） | **12G** | **方式 A：单文件 `cosmoss-aio-v1`** | **`~11.2 GiB`（`te2b_dit20` 实测 `11.17 GiB`）** |
| **RTX 50 系列（Blackwell `sm_120`，极致档）** | `moss_base_dmd8_p2_nvfp4.safetensors`（`180 int8 + 72 nvfp4`）+ `TE 2B` | `~5.8 GiB` | **方式 A：散装或打包** | **`5.64 GiB`（实测，热态 `0.708–0.709s`）** |
| **NVIDIA 6 GB 显卡（流式加载）** | **`cosmoss-550a-v1.0.safetensors`** 或 `550c` | **5.3G / 6.7G** | **方式 A + `--mode min_memory`** | **`~5.0–5.4 GiB`（流式分块解码）** |
| **NVIDIA Volta（Tesla V100，`sm_70`）** | `cosmoss-550a-v1.0.safetensors`（W4A8）或 `550c`（INT8） | **5.3G / 6.7G** | **Linux CUDA 12 SM70 构建**（见 [`docs/sm70.md`](docs/sm70.md)） | **`~5.37 / 6.75 GiB`** |
| **ComfyUI（任意 NVIDIA / Mac / Intel）** | 任意 MOSS-Image DiT + 8 步 DMD | — | **方式 C：ComfyUI-COSMOSS 节点** | **`~0.94 GiB`（TE）** |
| **Apple Silicon Mac（M1–M4，≥ 16 GB 统一内存）** | MLX P2 DiT（`4.01 GiB`） | `~4.9 GiB` | **方式 D：原生 MLX** | **`~4.0–4.9 GiB`** |
| **Intel / AMD CPU 与核显** | 配合远程 GPU 或离线 `--conditioning` | — | **方式 E：OpenVINO / 分离部署** | **CPU / iGPU** |

> 此前 `36 bf16 + 216 int4_convrot256` 的 Universal W4A4 版已撤回并由 **`cosmoss-550a-v1.0.safetensors`（Universal W4A8 `g32` Lloyd-Max MSE，`5.3G`）** 替代。
> AMD ROCm 7（`moss-infer-hip`，见 [`docs/hip.md`](docs/hip.md)）和 Vulkan 兜底后端（`moss-infer-vulkan`，见 [`docs/vulkan.md`](docs/vulkan.md)）当前支持标准 BF16 `reference` 档位文生图。

---

## 三、官方 `COSMOSS/` 单目录结构与 `cosmoss.json`

COSMOSS 采用**扁平单目录打包**（`format: "cosmoss-bundle-v1"`），**不再需要** `model_index.json`、`transformer/config.json`、`text_encoder/config.json` 或 `vae/config.json` 等扩散框架外壳目录，也无需下载 `18 GiB` 的原版 9B `text_encoder/` 权重。

```text
COSMOSS/
├── cosmoss.json                              # 一键自动发现与调度清单（cosmoss-bundle-v1）
├── tokenizer.json                            # Qwen3.5 分词器
├── vae.safetensors                           # FLUX.2 VAE 权重
├── cosmoss-te-2b-w4a8.safetensors            # COSMOSS-TE 2B 原生 C++ 权重（0.98 GiB GPU + CPU-mmap INT8 词表）
├── cosmoss-dit-8step-rtx50-nvfp4.safetensors # [RTX 50] 8 步预烘焙 DMD P2 DiT（~3.8 GiB）
├── cosmoss-dit-8step-int8.safetensors        # [全平台] 8 步预烘焙 DMD INT8 DiT（~5.1 GiB，550C 采用）
├── cosmoss-dit-base-int8.safetensors         # [可选]   20 步基础 INT8 DiT（用于图生图/重绘/高清修复/编辑）
├── time_embedding.safetensors                # 8 步 DMD FP32 时间嵌入
├── dataspace.safetensors                     # 8 步 DataSpace 采样调度表（仅文生图）
└── cartridges/                               # COSMOSS Concept Cartridges 热插拔概念卡带目录
    └── example_char.safetensors
```

### `cosmoss.json` 示例

```json
{
  "format": "cosmoss-bundle-v1",
  "name": "COSMOSS",
  "version": "1.0.0",
  "tokenizer": "tokenizer.json",
  "vae": "vae.safetensors",
  "text_encoder": "cosmoss-te-2b-w4a8.safetensors",
  "dit": {
    "8step_nvfp4": "cosmoss-dit-8step-rtx50-nvfp4.safetensors",
    "8step_int8": "cosmoss-dit-8step-int8.safetensors",
    "base_int8": "cosmoss-dit-base-int8.safetensors"
  },
  "dmd8": {
    "time_embedding": "time_embedding.safetensors",
    "dataspace": "dataspace.safetensors",
    "steps": 8,
    "cfg": 1.0,
    "baked_lora": true
  },
  "base_defaults": {
    "steps": 20,
    "cfg": 3.0
  },
  "cartridges_dir": "cartridges"
}
```

- 在 `dit` 中还可按需填入 `"base_nvfp4"` 与 `"base_int8"`；引擎会根据当前显卡能力（是否支持 NVFP4）与任务类型自动选择实际存在的最优文件。
- 使用导出脚本时可附加 `--write-cosmoss-json` 自动生成上述清单（见第四节）。

---

## 四、获取引擎与准备权重

### 4.1 下载预编译包（GitHub Releases / Actions）

仓库的 [`.github/workflows/release.yml`](.github/workflows/release.yml) 与 [`.github/workflows/build.yml`](.github/workflows/build.yml) 自动构建并发布带 `SHA256SUMS` 校验的预编译包：

- **NVIDIA Ampere+（RTX 30 / 40 / 50）**：Linux / Windows × CUDA 12 / CUDA 13（`linux-cuda13`、`linux-cuda12`、`windows-msvc-cuda13`、`windows-msvc-cuda12`，每款同时提供自带 cuBLASLt 完整包与体积更小的 `-system-cuda` 包）。
- **NVIDIA Turing（RTX 20 / T4，`sm_75`）**：Windows CUDA 13（`windows-msvc-cuda13-sm75`，见 [`docs/sm75.md`](docs/sm75.md)）。
- **NVIDIA Volta（Tesla V100，`sm_70`）**：Linux CUDA 12（`linux-cuda12-sm70`，见 [`docs/sm70.md`](docs/sm70.md)）。
- **AMD ROCm 7 / Vulkan**：`moss-infer-hip`（Linux）、`moss-infer-vulkan`（Linux & Windows）。

### 4.2 源码编译

依赖：CUDA 12.x 或 13.x、CMake ≥ 3.28、Ninja（Linux 需 GCC ≥ 12；Windows 需 VS 2022 x64 开发者命令行）。

```bash
# 标准 Ampere+（sm_80 / 89 / 120）
cmake --preset linux-cuda13 && cmake --build --preset linux-cuda13

# RTX 20 / Turing（sm_75）额外加 -DMOSSINFER_SM75=ON
cmake -B build -DCMAKE_BUILD_TYPE=Release -DMOSSINFER_SM75=ON && cmake --build build -j

# Tesla V100 / Volta（sm_70）
cmake --preset linux-cuda12-sm70 && cmake --build --preset linux-cuda12-sm70
```

### 4.3 自行量化 DiT 与导出 `COSMOSS-TE 2B`（可选）

如果不想直接下载成品包，可基于官方 `OpenMOSS-Team/MOSS-Image-Base`、`lodestones/MOSS-Image-Base-8-steps-dmd` 与训练 checkpoint 自行生成：

```bash
# 1) 全平台通用 8 步 W4A8 DiT（3.66 GiB，550A 主推：168 INT8 注意力 + 84 W4A8 g32 Lloyd-Max MSE FFN）
moss-infer quantize ./MOSS-Image-Base/transformer \
  --format w4a8 --w4a8-group 32 --codebook lloyd_max --recipe mse --keep all_ffn \
  --lora ./base8/lora.safetensors --lora-scale 1.0 \
  -o ./COSMOSS/cosmoss-dit-8step-w4a8.safetensors

# 2) RTX 50 Blackwell 8 步 P2 NVFP4 DiT（~3.93 GiB）
moss-infer quantize ./MOSS-Image-Base \
  --format nvfp4 --recipe mse --keep boundary_attn \
  --lora ./base8/lora.safetensors --lora-scale 1.0 \
  -o ./COSMOSS/cosmoss-dit-8step-rtx50-nvfp4.safetensors

# 3) 全平台通用 8 步 INT8 DiT（~5.04 GiB，RTX 20/30/40/50 通用，550C 采用）
moss-infer quantize ./MOSS-Image-Base \
  --format int8 --fuse-qkv \
  --lora ./base8/lora.safetensors --lora-scale 1.0 \
  -o ./COSMOSS/cosmoss-dit-8step-int8.safetensors

# 4) 可选：20 步基础 INT8 DiT（供图生图 / 重绘 / 高清修复 / 编辑自动切换）
moss-infer quantize ./MOSS-Image-Base \
  --format int8 --fuse-qkv \
  -o ./COSMOSS/cosmoss-dit-base-int8.safetensors
```

导出 `COSMOSS-TE 2B` 并自动写出 `cosmoss.json`（需安装 PyTorch、NumPy、safetensors）：

```bash
# 原生 C++ 单文件（0.98 GiB GPU 权重 + CPU-mmap INT8 词表，附带生成 cosmoss.json）
python -m tools.seft_comb_deploy.export_portable \
  --arm-dir ./cosmoss_te_2b_ckpt \
  --format cpp_sub1g \
  --write-cosmoss-json \
  -o ./COSMOSS/cosmoss-te-2b-w4a8.safetensors

# ComfyUI / PyTorch 便携包（0.94 GiB GPU 权重）
python -m tools.seft_comb_deploy.export_portable \
  --arm-dir ./cosmoss_te_2b_ckpt \
  --format pt_sub1g \
  -o ./cosmoss_te_2b_pt

# Intel / AMD CPU & iGPU OpenVINO IR 包（需 pip install openvino nncf）
python -m tools.seft_comb_deploy.export_portable \
  --arm-dir ./cosmoss_te_2b_ckpt \
  --format openvino \
  -o ./cosmoss_te_2b_openvino

# Apple Silicon Mac MLX 包
python -m tools.seft_comb_deploy.export_portable \
  --arm-dir ./cosmoss_te_2b_ckpt \
  --format mlx_sub1g \
  -o ./cosmoss_te_2b_mlx
```

---

## 五、部署方式详解

### 方式 A：纯 C++20/CUDA 零 Python（推荐）

#### A.0 单文件 All-in-One Checkpoint（`cosmoss-aio-v1`，最简单）

`cosmoss-550a-v1.0.safetensors`（`5.3G`）、`cosmoss-550c-v1.0.safetensors`（`6.7G`）和 `cosmoss-550w-v1.0.safetensors`（`12G`）已内置 DiT、`COSMOSS-TE 2B`、FLUX.2 VAE decoder、`tokenizer.json` 及默认参数（`550A`/`550C` 另含 DMD8 `time_embedding` 与 `dataspace`），无需任何额外目录或参数：

```bash
# COSMOSS 550A v1.0（Universal W4A8，5.3G，8 步极速，全系 RTX 20–50，自动 --tier high）
./moss-infer generate --model ./cosmoss-550a-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550a.png

# COSMOSS 550C v1.0（Universal INT8，6.7G，8 步极速，8 GB+ 原生常驻直跑）
./moss-infer generate --model ./cosmoss-550c-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550c.png

# COSMOSS 550W v1.0（Universal BF16，12G，20 步画质旗舰，对齐原版 9B）
./moss-infer generate --model ./cosmoss-550w-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶，放在深色木桌上" \
  -o out_550w.png
```

自行打包单文件可用 [`tools/seft_comb_deploy/pack_cosmoss_aio.py`](tools/seft_comb_deploy/pack_cosmoss_aio.py)（流式分块拷贝，内存 `<128 MiB`；Universal W4A8 传 `--preset 550a`，Universal INT8 传 `--preset 550c --tier high`，Universal BF16 传 `--preset 550w`）。

#### A.1 模块化单目录开箱即用（`cosmoss.json`）

```bash
./moss-infer generate --model ./COSMOSS \
  --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶，放在深色木桌上" \
  -o out.png
```

- **当前目录自动发现**：当工作目录本身包含 `./cosmoss.json` 时，甚至可以省略 `--model`：
  ```bash
  cd ./COSMOSS
  ../moss-infer generate --prompt "A red ceramic mug on the left of a blue glass vase on a wooden table." -o out.png
  ```
- 开启 `cosmoss.json` 自动调度后，引擎会自动：
  1. 根据显卡是否支持 NVFP4 选取 `8step_nvfp4 -> 8step_int4 -> 8step_int8`；
  2. 自动绑定 `time_embedding.safetensors`、`dataspace.safetensors`、`steps=8`、`cfg=1.0`；
  3. 自动推断 `--tier`（`nvfp4` / `int4` → `turbo`，`int8` → `high`，`bf16` → `reference`）；
  4. **绝不重复叠加 LoRA**（详见下方防双重叠加保护说明）。

#### A.2 4–6 GB 显卡流式运行

```bash
./moss-infer generate --model ./COSMOSS \
  --mode min_memory --vram-budget 5.0 \
  --prompt "一只橘猫坐在窗台上看雨" -o lowvram.png
```

`COSMOSS-TE 2B` 逐层流式执行时峰值工作区 `<350 MiB`，同时引擎按需分块流式加载 DiT，避免 4–6 GB 显卡爆显存或反复重载。

#### A.3 显式手动参数（高级用法 / 非 `cosmoss.json` 目录）

> 使用标准非 `cosmoss.json` 目录时，仍需显式传入 `--tier`（`turbo` / `high` / `reference`），保持与上游 `moss-infer` CLI 100% 兼容。

```bash
./moss-infer generate \
  --model ./COSMOSS \
  --te ./COSMOSS/cosmoss-te-2b-w4a8.safetensors \
  --dit ./COSMOSS/cosmoss-dit-8step-int8.safetensors \
  --vae ./COSMOSS/vae.safetensors \
  --distill ./base8 \
  --tier high \
  --size 1024x1024 --seed 42 \
  --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶" \
  -o out.png
```

> **预烘焙 DMD8 LoRA 防双重叠加保护**：预烘焙的 `cosmoss-dit-8step-*.safetensors` 权重在其 safetensors 元数据中标记 `"baked_dmd_lora": "true"`（或 `"mossinfer_baked_dmd": "true"`），同时 `cosmoss.json` 的 `dmd8.baked_lora` 为 `true`。即使你手动传入 `--distill ./base8`，引擎也会**自动跳过** `lora.safetensors` 并向 `stderr` 打印提示，仅加载 `time_embedding.safetensors` 与 `dataspace.safetensors`，确保绝不会重复叠加 LoRA。

#### A.4 图生图 / 局部重绘 / 高清修复 / ControlNet / 图像编辑

> **重要限制说明**：8 步 `dataspace` 蒸馏采样**仅支持文生图（txt2img）**。
> 当传入 `--init-image`、`--mask`、`--hires` 或 `--reference` 时，`cosmoss.json` 会**自动切换**至基础 20 步 DiT（按 `base_nvfp4 -> base_int4 -> base_int8` 优先级）与 `base_defaults`（`steps=20`、`cfg=3.0`）。若目录内缺少 `cosmoss-dit-base-*.safetensors`，CLI 会明确报错提示缺失文件名。

```bash
# 图生图（自动切换 cosmoss-dit-base-*，20 步 / CFG=3.0）
./moss-infer generate --model ./COSMOSS \
  --init-image ./input.png --strength 0.65 \
  --prompt "oil painting style, warm golden sunset light" -o img2img.png

# 局部重绘（白色区域重绘，黑色区域保留）
./moss-infer generate --model ./COSMOSS \
  --init-image ./input.png --mask ./mask.png --strength 0.85 \
  --prompt "a blue glass vase filled with sunflowers" -o inpaint.png

# 高清修复（先基础尺寸出图，再 Lanczos 放大并精修）
./moss-infer generate --model ./COSMOSS \
  --size 1024x1024 --hires 1.5 --hires-strength 0.45 \
  --prompt "alpine lake cabin at dawn, crisp reflections" -o hires.png

# ControlNet 色彩 / 深度控制（Ampere+）
./moss-infer generate --model ./COSMOSS \
  --dit ./COSMOSS/cosmoss-dit-base-int8.safetensors --tier high \
  --control ./moss_depth_control.safetensors --control-scale 1.0 \
  --control-image depth=./depth.png --control-strength 0.9 \
  --steps 20 --cfg 3.0 --prompt "minimalist concrete museum atrium" -o ctrl.png

# MOSS-Image-Edit 参考图编辑（最多 4 张，原图放首位）
./moss-infer generate --model ./COSMOSS \
  --lora ./moss-edit-lora.safetensors \
  --reference ./source.png --reference-max-edge 512 \
  --prompt "replace the ceramic mug with a green teapot" -o edit.png
```

---

### 方式 B：COSMOSS Concept Cartridges（概念卡带热插拔）

由于 2B 编码器的参数化长尾百科知识小于 9B 模型，**COSMOSS Concept Cartridges**（`format: "cosmoss-cartridge-v1"`，单个 `.safetensors` 仅数十 KB）可在不重训编码器的前提下，为特定冷门实体、原创角色或品牌元素热插拔注入视觉条件表征。

#### B.1 共享 `.safetensors` 格式

一张概念卡带至少包含以下一种 BF16 / F32 张量（所有数值须有限）：
- `concept_tokens`：`[R, 4096]` 或 `[1, R, 4096]`（`1 <= R <= 256`），按 `scale` 缩放后**精确拼接在 7 个 MOSS 对话后缀 token 之前**（多张卡带按 CLI/节点顺序串联）。
- `concept_mid`：`[2048]`、`[1, 2048]` 或 `[S, 2048]`，按 `scale` 缩放后加到金字塔融合输出（进入 4 层双向精炼头前）。注意：中层 `concept_mid` 仅支持 PyTorch（CUDA / CPU / MPS）、MLX 与原生 C++ `moss-infer`；OpenVINO 后端支持 `concept_out` 与 `concept_tokens`。
- `concept_out`：`[4096]`、`[1, 4096]` 或 `[S, 4096]`，按 `scale` 缩放后加到读出层输出（在 `concept_tokens` 拼接前）。

#### B.2 在 C++ CLI 中热插拔（与 ComfyUI / MLX 通用同一文件）

```bash
# 直接指定路径或 cartridges/ 目录下的裸名；可多次重复串联
./moss-infer generate --model ./COSMOSS \
  --cartridge ./COSMOSS/cartridges/char.safetensors --cartridge-scale 1.0 \
  --cartridge style_neon --cartridge-scale 0.7 \
  --prompt "char standing in a rainy cyberpunk alley" -o char.png
```

#### B.3 制作、校验与合并概念卡带（`cosmoss_cartridge.py`）

使用 [`tools/seft_comb_deploy/cosmoss_cartridge.py`](tools/seft_comb_deploy/cosmoss_cartridge.py) 提供的 4 个子命令（可通过 `--help` 查看完整参数）：

- **`extract-teacher`**：从 9B 教师模型编码（或离线 `.safetensors` 条件张量）中在约 **3 秒**内提取紧凑 `concept_tokens` / `concept_out` 残差（支持 `--num-tokens R`）。
- **`optimize`**：使用轻量级 PyTorch 优化器对目标条件张量做带 L2 正则的少样本 `concept_tokens` 拟合。
- **`merge`**：按权重混合或串联多张卡带为单个 `.safetensors`。
- **`inspect`**：校验 `cosmoss-cartridge-v1` 元数据、张量形状、范数及字节大小。

---

### 方式 C：ComfyUI 自定义节点（`ComfyUI-COSMOSS`）

1. 将 [`tools/comfyui_moss_v82/`](tools/comfyui_moss_v82/) 复制到 `ComfyUI/custom_nodes/comfyui_moss_v82/`。
2. 将导出的 `cosmoss_te_2b_pt/`（或 `cosmoss_te_2b_openvino/`）放到 `ComfyUI/models/text_encoders/`。
3. 重启 ComfyUI，在 **`COSMOSS`** 分类下使用（零 `transformers` 版本依赖，并保留旧类名向后兼容）：
   - **`COSMOSS Loader (<1 GiB)`**：加载 `<1 GiB` 便携编码器目录（4–6 GB 显卡建议开启 `offload_after_encode = true`）。
   - **`COSMOSS Apply Cartridge`**：可串联挂载多张 `cosmoss-cartridge-v1` 概念卡带，配置 `cartridge_path`、`scale` 与 `enabled`（不修改上游句柄）。
   - **`COSMOSS Text Encode`**：替代原版 9B `CLIPTextEncode`，输出标准 `[1, S, 4096]` BF16 `CONDITIONING`（8 步 DMD `cfg=1.0` 仅需连接正向节点）。
   - **`COSMOSS Save Conditioning`**：导出 `positive` / `negative` `.safetensors`，供 `moss-infer --conditioning` 使用。
4. 内置开箱即用示例工作流：
   - [`tools/comfyui_moss_v82/workflows/cosmoss_8step_txt2img.json`](tools/comfyui_moss_v82/workflows/cosmoss_8step_txt2img.json)
   - [`tools/comfyui_moss_v82/workflows/cosmoss_img2img_inpaint.json`](tools/comfyui_moss_v82/workflows/cosmoss_img2img_inpaint.json)

---

### 方式 D：Apple Silicon Mac 原生 MLX（端到端 8 步）

零 PyTorch / diffusers / Pillow 依赖，单机统一内存峰值约 `4.0–4.9 GiB`：

```bash
# 1) 一键转换官方 DiT + base8 DMD LoRA 为 MLX 原生 P2 混合精度（~4.01 GiB，实测约 9.7 s）
python tools/seft_comb_deploy/export_dit_mlx.py \
  --base OpenMOSS-Team/MOSS-Image-Base \
  --dmd base8 \
  --profile p2_hadamard \
  -o ./releases/moss-dit-base-dmd8-mlx-p2

# 2) 端到端 8 步 DataSpace 出图（注：mlx_generate.py 暂不接收 --cartridge 参数；
#    MLX 上使用 cosmoss-cartridge-v1 请调用 mlx_encoder.py 的 encode/encode_pair(..., cartridges=...)
#    或通过 moss_lite_gen.py --te-bundle ./cosmoss_te_2b_mlx --cartridge ... 传入）
python tools/seft_comb_deploy/mlx_generate.py \
  --te ./cosmoss_te_2b_mlx \
  --dit ./releases/moss-dit-base-dmd8-mlx-p2 \
  --prompt "一只戴着复古飞行员护目镜的橘猫坐在霓虹雨夜的东京街角咖啡馆窗边，暖黄色台灯，电影级景深，摄影写实" \
  --size 1024x1024 --steps 8 --seed 42 \
  -o mac_out.png
```

---

### 方式 E：Intel / AMD OpenVINO 与跨后端 `--conditioning` 分离部署

如果你想把编码器放在 CPU、OpenVINO iGPU、Apple MLX 或另一台设备上运行，再由 NVIDIA 机器执行 DiT 采样：

```bash
# 一键启动器（自动释放编码器显存后再拉起 moss-infer，支持 --model 与 --cartridge / --cartridge-scale）
# 注意：OpenVINO 后端支持 concept_out 与 concept_tokens；含 concept_mid 的卡带请改用 PyTorch、MLX 或原生 C++ moss-infer
python tools/seft_comb_deploy/moss_lite_gen.py \
  --model ./COSMOSS \
  --moss-bin ./moss-infer \
  --te-bundle ./cosmoss_te_2b_openvino \
  --device openvino:CPU \
  --cartridge ./COSMOSS/cartridges/char.safetensors --cartridge-scale 1.0 \
  --prompt "A red ceramic mug on the left of a blue glass vase on a wooden table." \
  -o out.png
```

手动两步法同样受原生支持：任何工具写出含 `positive`（及可选 `negative`）的 BF16/F32 `[S, 4096]` `.safetensors` 文件后，直接传入：

```bash
./moss-infer generate --model ./COSMOSS --conditioning ./pair.safetensors -o out.png
```

---

## 六、开源协议与上游致谢

COSMOSS 遵循 **Apache-2.0** 协议发布（详见 [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE) 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。

衷心感谢以下上游开源项目与模型：
- **`mossimage.cpp` / MossInfer**（Apache-2.0）：原生 C++/CUDA 推理与量化引擎
- **[`OpenMOSS-Team/MOSS-Image-Base`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)**（Apache-2.0）：基础 DiT 与 FLUX.2 VAE 图像生成管线
- **[`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B)**（Apache-2.0）：COSMOSS-TE 2B 语言主干网络
- **[`lodestones/MOSS-Image-Base-8-steps-dmd`](https://huggingface.co/lodestones/MOSS-Image-Base-8-steps-dmd)**：8 步 DataSpace DMD 蒸馏权重与时间嵌入
