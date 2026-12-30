# MOSS-Image 5.1 GiB Lite Stack 部署指南（v8.2 编码器 + P2 DiT + 8-step DMD）

本指南面向终端用户，说明如何将 **SEFT-COMB v8.2（`<1 GiB` GPU 显存）** + **P2 混合精度 8 步 DMD DiT（`3.3–3.8 GiB`）** 部署到个人电脑、工作站或 ComfyUI 中。

> **对比原版 `28.5 GiB` 全精度栈（18 GiB Qwen3.5-9B + 10.5 GiB BF16 DiT）**：
> - **显存占用**：总 GPU 显存从 `28.5 GiB` 降至 **`~5.1 GiB`**（下降 **82%**），8 GB 显卡可全程常驻免换页，4–6 GB 显卡配合 `mossimage.cpp` 流式加载同样可流畅出图。
> - **出图速度**：8 步 DMD 在 RTX 50 / Blackwell 上 **`~0.5 s/张`**（相对原版 20 步 `4.55×` 提速）。
> - **实测画质与遵循度（128 题全量盲测）**：
>   - 20 步 Stock + `v8.2`：Strict **`80/128 (62.50%)`**（超越原版 18 GiB 9B 的 `64/128` 整整 **+16 题**）。
>   - 8 步 P2 `3.8 GiB` DMD + `v8.2`：Strict **`78/128 (60.94%)`**，Soft **`0.9107`**（历史最高）。

---

## 一、按硬件选择你的部署方案

| 你的硬件 | 推荐 DiT 文件 | 推荐 v8.2 编码器格式 | 推荐运行方式 | 峰值显存 |
| :--- | :--- | :--- | :--- | :---: |
| **RTX 50 系列（Blackwell `sm_120`）** | `moss_base_dmd8_p2_nvfp4.safetensors` (`~3.8 GiB`) | `v82_cpp_sub1g.safetensors`（单文件原生 C++） | **方式 A：纯 C++ 零 Python** | **~5.1 GiB** |
| **RTX 20 / 30 / 40（`sm_75 / 80 / 89`，≥ 8 GB）** | `moss_base_dmd8_p2_int4.safetensors` (`~3.3 GiB`) 或 `p2_int8.safetensors` (`~4.9 GiB`) | `v82_cpp_sub1g.safetensors` | **方式 A：纯 C++ 零 Python** | **~4.6–6.2 GiB** |
| **NVIDIA 4–6 GB 老显卡（GTX 1660 / RTX 3050 4G 等）** | 同上（引擎自动开启 **DiT 分块流式加载**） | `v82_cpp_sub1g.safetensors`（逐层加载仅需 `<350 MiB`） | **方式 A + `--mode min_memory`** | **< 4.0 GiB** |
| **ComfyUI 用户（任意 NVIDIA / Mac / Intel）** | 任意 MOSS-Image DiT + `base8` DMD | `v82_pt_sub1g/`（或 `v82_openvino/`） | **方式 C：ComfyUI 自定义节点** | **~0.99 GiB（TE）** |
| **Apple Silicon Mac（M1/M2/M3/M4，16 GB+）** | `MOSS-Image-SFT-MLX-8bit` | `v82_mlx_sub1g/` | **方式 D：原生 MLX** | **~0.99 GiB（TE）** |

---

## 二、准备模型文件

1. **基础目录（仅需配置文件 + 分词器 + VAE，完全不需要下载 18 GiB 的 `text_encoder/` 权重！）**：
   - 从 `OpenMOSS-Team/MOSS-Image-Base` 下载 `model_index.json`、`tokenizer/`、`transformer/config.json`、`vae/`。
2. **8 步 DMD 加速包（推荐）**：
   - 下载 `lodestones/MOSS-Image-Base-8-steps-dmd` 到本地目录（如 `./base8/`）。
3. **DiT 量化权重（二选一：直接下载成品，或用 `moss-infer quantize` 自转）**：
   - **RTX 50 Blackwell（`~3.8 GiB`，128 题零损）**：
     ```bash
     moss-infer quantize ./MOSS-Image-Base \
       --format nvfp4 --recipe mse --keep boundary_attn \
       --lora ./base8/lora.safetensors --lora-scale 1.0 \
       -o ./dit_p2_releases/moss_base_dmd8_p2_nvfp4.safetensors
     ```
   - **全平台通用（RTX 20/30/40/50 均可，`~3.3 GiB`）**：
     ```bash
     moss-infer quantize ./MOSS-Image-Base \
       --format int4 --recipe mse --fuse-qkv \
       --keep-bf16 'layers.0.*,layers.1.*,layers.2.*,layers.39.*,layers.40.*,layers.41.*,layers.*.proj.qkv,layers.*.proj.o' \
       --lora ./base8/lora.safetensors --lora-scale 1.0 \
       -o ./dit_p2_releases/moss_base_dmd8_p2_int4.safetensors
     ```
   - **全平台无损 INT8（`~4.9 GiB`）**：
     ```bash
     moss-infer quantize ./MOSS-Image-Base \
       --format int8 --fuse-qkv \
       --lora ./base8/lora.safetensors --lora-scale 1.0 \
       -o ./dit_p2_releases/moss_base_dmd8_int8.safetensors
     ```
4. **导出 `v8.2` 编码器（从 Colab `v82_2b_canon_dmd8` checkpoint 一次性转换，约 20 秒）**：
   ```bash
   # 1) 导出原生 C++ 单文件（~1.48 GiB 磁盘，~0.99 GiB GPU 权重，0-Python 直接运行）
   python -m tools.seft_comb_deploy.export_portable \
     --arm-dir ./v82_2b_v6_interleaved_bidir4_canon_dmd8 \
     --format cpp_sub1g \
     -o ./v82_cpp_sub1g.safetensors

   # 2) 导出 ComfyUI / PyTorch 便携包（~0.99 GiB GPU 显存）
   python -m tools.seft_comb_deploy.export_portable \
     --arm-dir ./v82_2b_v6_interleaved_bidir4_canon_dmd8 \
     --format pt_sub1g \
     -o ./v82_pt_sub1g

   # 3) （可选）导出 Intel/AMD CPU & iGPU OpenVINO IR 包（需 pip install openvino nncf）
   python -m tools.seft_comb_deploy.export_portable \
     --arm-dir ./v82_2b_v6_interleaved_bidir4_canon_dmd8 \
     --format openvino \
     -o ./v82_openvino

   # 4) （可选）在 Apple Silicon Mac 上导出 MLX 包
   python -m tools.seft_comb_deploy.export_portable \
     --arm-dir ./v82_2b_v6_interleaved_bidir4_canon_dmd8 \
     --format mlx_sub1g \
     -o ./v82_mlx_sub1g
   ```

---

## 三、部署方式详解

### 方式 A：纯 C++20/CUDA 零 Python 原生运行（最快、最省心，推荐！）

1. **编译 `moss-infer`**（RTX 20 Turing 额外加 `-DMOSSINFER_SM75=ON`）：
   ```bash
   cmake -B build -DCMAKE_BUILD_TYPE=Release -DMOSSINFER_SM75=ON
   cmake --build build -j
   ```
2. **一条命令直接出图（无需任何 Python 环境，自动识别 `v8.2` 架构与 CPU-mmap 词表）**：
   ```bash
   ./build/moss-infer generate \
     --model ./MOSS-Image-Base \
     --te ./v82_cpp_sub1g.safetensors \
     --dit ./dit_p2_releases/moss_base_dmd8_p2_nvfp4.safetensors \
     --distill ./base8 \
     --tier turbo \
     --size 1024x1024 --seed 42 \
     --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶，放在深色木桌上" \
     -o out.png
   ```
   - 使用全平台 `p2_int4.safetensors` 时同样使用 `--tier turbo`；使用 `int8.safetensors` 时改为 `--tier high`。
   - **4–6 GB 小显存显卡**：加上 `--mode min_memory`（或 `--vram-budget 5.5`），引擎会自动把剩余 DiT 块流式加载，编码器仅占 `<350 MiB` 显存且不触发 DiT 反复重载。
   - **验证文件元信息**：`./build/moss-infer inspect ./v82_cpp_sub1g.safetensors` 会直接显示 `seft_comb_v6_2b (w4a8)`。

---

### 方式 B：外部 `--conditioning` 与一键启动器（跨机器 / 跨后端分离部署）

如果你想把编码器放在 CPU / OpenVINO / Apple MLX / 另一张卡上跑，或者直接驱动任意已编译的 `moss-infer`：

1. **直接用一键启动器**（编码完成后自动释放编码器显存，再启动 `moss-infer --conditioning`）：
   ```bash
   python tools/seft_comb_deploy/moss_lite_gen.py \
     --moss-bin ./build/moss-infer \
     --model ./MOSS-Image-Base \
     --dit ./dit_p2_releases/moss_base_dmd8_p2_int4.safetensors \
     --distill ./base8 \
     --te-bundle ./v82_pt_sub1g \
     --device cuda \
     --prompt "A red ceramic mug on the left of a blue glass vase on a wooden table." \
     -o out.png
   ```
2. **手动两步法（`--conditioning` 协议）**：
   - 任何导出脚本生成包含 `positive`（BF16/F32 `[S, 4096]`）和可选 `negative`（`cfg=1.0` 时可省略）的 `.safetensors` 文件后，直接喂给 `moss-infer`（无需 `--te none`，CLI 会自动跳过 9B 文本编码器）：
   ```bash
   ./build/moss-infer generate \
     --model ./MOSS-Image-Base \
     --dit ./dit_p2_releases/moss_base_dmd8_p2_nvfp4.safetensors \
     --distill ./base8 \
     --conditioning ./pair.safetensors \
     --tier turbo -o out.png
   ```

---

### 方式 C：ComfyUI 自定义节点（零侵入替换 18 GiB 9B）

1. 将 [`tools/comfyui_moss_v82/`](tools/comfyui_moss_v82/) 整个目录复制到 `ComfyUI/custom_nodes/comfyui_moss_v82/`。
2. 将导出的 `v82_pt_sub1g/`（或 `v82_openvino/`）放到 `ComfyUI/models/text_encoders/v82_pt_sub1g/`。
3. 重启 ComfyUI，在工作流中添加：
   - **`MOSS-Image Lite v8.2 Encoder Loader (<1 GiB)`**：选择 `v82_pt_sub1g` 目录（4–6 GB 显卡勾选 `offload_after_encode = true`）。
   - **`MOSS-Image Lite v8.2 Text Encode`**：直接替代原版 9B `CLIPTextEncode`，输出标准 `CONDITIONING` 接入 MOSS DiT / KSampler（8 步 DMD `cfg=1.0` 只需连一个正向节点即可）。
4. 本节点不依赖 `transformers` 版本，兼容任意现有 ComfyUI Python 环境。

---

### 方式 D：Apple Silicon Mac 原生 MLX（完整 5 GiB 8 步端到端）

1. **一键把原版 DiT + `base8` DMD LoRA 转成 MLX 原生 P2 混合精度**（首尾 6 层 + Attention 8-bit、中段 36 层 FFN Hadamard-256 4-bit，FP32 DMD `time_embedding`，约 `4.01 GiB`，Apple Silicon GPU 上 ~10 秒完成）：
   ```bash
   python tools/seft_comb_deploy/export_dit_mlx.py \
     --base OpenMOSS-Team/MOSS-Image-Base \
     --dmd base8 \
     --profile p2_hadamard \
     -o ./releases/moss-dit-base-dmd8-mlx-p2
   ```
2. **原生 MLX 端到端 8 步出图**（`v8.2` `<1 GiB` + P2 DiT `4.01 GiB` + DataSpace 8 步 `CFG=1.0` + Flux2 VAE，零 PyTorch / diffusers / Pillow 依赖）：
   ```bash
   python tools/seft_comb_deploy/mlx_generate.py \
     --te ./releases/v82-2b-canon-dmd8-mlx-sub1g-cpuemb \
     --dit ./releases/moss-dit-base-dmd8-mlx-p2 \
     --prompt "一只戴着复古飞行员护目镜的橘猫坐在霓虹雨夜的东京街角咖啡馆窗边，暖黄色台灯，电影级景深，摄影写实" \
     --size 1024x1024 --steps 8 --seed 42 \
     -o mac_out.png
   ```
   （若仅需 20 步原版流匹配，或导出 conditioning 给局域网 NVIDIA GPU 机器，仍可使用 `python -m tools.seft_comb_deploy.run_local`。）
