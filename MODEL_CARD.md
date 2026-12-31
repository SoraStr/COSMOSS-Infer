---
license: apache-2.0
language:
  - zh
  - en
pipeline_tag: text-to-image
library_name: cosmoss
base_model:
  - OpenMOSS-Team/MOSS-Image-Base
  - Qwen/Qwen3.5-2B
  - lodestones/MOSS-Image-Base-8-steps-dmd
base_model_relation: quantized
tags:
  - text-to-image
  - moss-image
  - cosmoss
  - diffusion
  - dit
  - dmd
  - quantized
  - w4a8
  - int8
  - nvfp4
  - bilingual
  - comfyui
  - mlx
  - cuda
---

# COSMOSS

基于 MOSS Image 深度开发的低显存（全栈最小 5.6GiB）通用高精度图像生成模型。支持世界知识热插拔。通过多项技术最大化保留基座模型的能力并进行后训练，在多个指标下超越原 MOSS-Image-Base 全栈（原版约 28.5 GiB）。

单文件 `.safetensors` 下载即用，不依赖 Python 运行环境，在普通消费级显卡上也能秒级生成 1024x1024 图片。

## 选哪个版本

根据你的显卡显存和画质需求选一个文件即可：

| 文件名 | 适用显卡 | 步数 | 文件大小 | 1024x1024 实测显存峰值 | 1024x1024 实测速度 | 适用场景 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `cosmoss-550a-v1.0.safetensors` | RTX 20 / 30 / 40 / 50 | 8 步 | 5.3G | 5.37 GiB | 0.87s/张（热态） | 8 步轻量版，默认推荐（W4A8） |
| `cosmoss-550c-v1.0.safetensors` | RTX 20 / 30 / 40 / 50 | 8 步 | 6.7G | 6.75 GiB | 1.01s/张（首帧） | 8 步均衡版，全量 INT8 |
| `cosmoss-550w-v1.0.safetensors` | RTX 20 / 30 / 40 / 50 | 20 步 | 12G | 11.17 GiB | 5.68s/张（热态） | 20 步画质版（BF16） |
| RTX 50 `NVFP4` 组合 | 仅限 RTX 50 系列 | 8 步 | 约 5.8G | 5.64 GiB | 0.71s/张（热态） | RTX 50 系列极致速度 |

- **550A（5.3G，8 步，显存最小）**
  默认推荐。下载最小，1024x1024 实测显存峰值 5.37 GiB，出图快（热态约 0.87 秒一张）。全系 NVIDIA 显卡都能跑，中文字和构图也稳。代价是 8 步模型的通病：画风比 20 步稍微偏亮、偏平涂一点。
  适合：6 GB 显存，或者想省硬盘、省显存、求快的人。

- **550C（6.7G，8 步，压缩更少）**
  和 550A 一样快（热态约 0.84 秒一张），只是内部没有把前馈层再压到 4-bit，全部保留 INT8。文件比 550A 大 1.4G，显存峰值 6.75 GiB。画质上限理论上比 550A 更稳一点，但速度差距微乎其微。
  适合：显存有 8 GB 或以上、同样想 8 步快出图的人。

- **550W（12G，20 步，画质最高）**
  图像生成部分完全保持原版 BF16 精度和完整 20 步，只把原版 18 GiB 的 9B 文本编码器换成了不到 1 GiB 的 2B 文本编码器（比原版全栈省下一半以上显存，1024x1024 实测 11.17 GiB）。速度比前两个慢很多（约 5.7 秒一张），但在厚涂质感、暗调光影和复杂开放场景上明显更稳（12 道开放场景题 11/12，`550C` 为 9/12，`550A` 为 7/12）。
  适合：显存 12 GB 或以上、不赶时间、最在意成图质感的人。

说明：
- 以上速度和显存均在 RTX PRO 6000 Blackwell（CUDA 原生推理引擎 `moss-infer`）下于 1024x1024 分辨率实测得到。实际速度随显卡型号变化，显存占用保持一致。
- 所有单文件已内置图像生成主体（DiT）、2B 文本编码器、图像解码器（VAE）和分词器，`550A` 与 `550C` 还内置了 8 步采样配置。

校验值（SHA256）：
- `cosmoss-550a-v1.0.safetensors`：`ddd1f5b2995283e83ee94f65a3f7481aa9341454b6d28c185265425346e92316`
- `cosmoss-550c-v1.0.safetensors`：`2de4538b476991cd84d3be07c43e0dff8b8cb1da8e68f1cfe30fde4e2638d210`
- `cosmoss-550w-v1.0.safetensors`：`44a613095c0b8a6825b45adf1e151f22ef2322051fe065e542e06c92f1b66a99`

## 对比原版 MOSS-Image-Base

下面是在 128 道中英双语组合指令测试题（覆盖数量、颜色绑定、空间位置、文字招牌、背景约束）和 12 道开放场景题上的对比结果：

| 配置 | 显存占用 | 步数 | 严格通过（128 题） | 中文严格 | 英文严格 | 综合分 | 计数 | 颜色绑定 | 空间位置 | 文字招牌 | 背景 | 开放场景（12 题） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原版 MOSS-Image-Base（9B + BF16） | ~28.5 GiB | 20 步 | 64/128 (50.00%) | 43.75% | 56.25% | 0.8736 | 53.91% | 81.25% | 89.84% | 100.00% | 100.00% | 10/12 (83.33%) |
| 550W（20 步画质版） | ~11.17 GiB | 20 步 | 80/128 (62.50%) | 60.94% | 64.06% | 0.8955 | 64.84% | 75.00% | 93.75% | 100.00% | 100.00% | 11/12 (91.67%) |
| 550C（8 步均衡版，INT8） | 6.75 GiB 峰值 | 8 步 | 66/128 (51.56%) | 46.88% | 56.25% | 0.8781 | 54.69% | 76.56% | 94.53% | 100.00% | 100.00% | 9/12 (75.00%) |
| 550A（8 步轻量版，W4A8） | 5.37 GiB 峰值 | 8 步 | 65/128 (50.78%) | 43.75% | 57.81% | 0.8752 | 54.69% | 73.44% | 95.31% | 98.44% | 100.00% | 7/12 (58.33%) |
| RTX 50 `NVFP4` 组合（8 步） | 5.64 GiB 峰值 | 8 步 | 78/128 (60.94%) | 57.81% | 64.06% | 0.9107 | 64.84% | 84.38% | 96.09% | 98.44% | 100.00% | 7/12 (58.33%) |

说明：表格中的显存峰值列统一为 1024x1024 分辨率。128 题与 12 题评估使用同一套提示词、512x512 分辨率、种子 13711 和盲评裁判 `Qwen/Qwen3-VL-8B-Instruct`；其中 `550C` 和 `550A` 在 A100 80G（`sm_80`、`q8_fp16`、`philox` 噪声）上由原生 `moss-infer` 实测（512x512 显存峰值分别为 5.63 GiB 和 4.24 GiB，热态均耗时 0.605s 和 0.651s），`550W` 和 `NVFP4` 组合来自 PyTorch 评估路径（噪声生成器与注意力实现不同，供参考对比）。

此外，在文本编码耗时对比中，2B 文本编码器为 `0.049s`，原版 9B 为 `0.407s`，快 8.3 倍。8 步版本在 15 张二次元 1024x1024 对比测试中平均 `0.708s/张`，比原版 20 步（`6.042s/张`）快 8.53 倍。

## 核心特点

### 1. 更小显存，更高指令遵循度
用 2B 文本编码器替代原版 18 GiB 的 9B 文本编码器，GPU 权重不到 1 GiB，词表通过 INT8 `mmap` 放在系统内存，文本编码速度大幅提升。配合基于 DiT 速度场的后训练蒸馏，在完全相同的 2B 编码器和 8 步模型上，128 题严格通过率从 `48/128 (37.50%)` 提升到 `78/128 (60.94%)`。

### 2. 低比特下保持画面和文字清晰
`550A` 使用全系 N 卡通用的 W4A8 混合精度方案，全部 42 层注意力投影保持 INT8，仅将 FFN 权重按组做 Lloyd-Max 4-bit 量化，运行时还原至 INT8 计算。中文霓虹灯招牌、海报文字、多物体位置绑定和手部结构均可清晰稳定输出。

### 3. 世界知识热插拔
模型支持直接挂载体积仅数十 KB 到数百 KB 的 `.safetensors` 概念插件，无需重新训练模型就能补充特定角色、物体、品牌或冷门概念。支持同时叠加多个插件，按权重调节强弱，兼容 C++ 命令行、ComfyUI 和 Apple Silicon MLX。

### 4. 多平台可用
提供纯 C++/CUDA 零 Python 推理，同时支持 ComfyUI 节点、Apple Silicon Mac 原生 MLX 和 Intel/AMD OpenVINO。

## 快速开始

### 命令行一键出图（推荐，无需 Python）

下载对应系统的 `moss-infer` 可执行文件和单个模型文件后，直接运行：

```bash
# 550A 通用轻量 8 步版（5.3G，推荐）
./moss-infer generate --model ./cosmoss-550a-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550a.png

# 550C 通用 INT8 8 步版（6.7G）
./moss-infer generate --model ./cosmoss-550c-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "赛博朋克日漫插画，雨夜中文霓虹招牌写着「夜光拉面」和「星云书店」" \
  -o out_550c.png

# 550W 通用 BF16 20 步画质版（12G）
./moss-infer generate --model ./cosmoss-550w-v1.0.safetensors \
  --size 1024x1024 --seed 42 \
  --prompt "左上方是一只红色陶瓷杯，右下方是一只蓝色玻璃花瓶，放在深色木桌上" \
  -o out_550w.png
```

如果显卡只有 6 GB 显存，可以在命令里加上 `--mode min_memory --vram-budget 5.0`。

### 热插拔世界知识插件

```bash
./moss-infer generate --model ./cosmoss-550a-v1.0.safetensors \
  --cartridge ./char.safetensors --cartridge-scale 0.75 \
  --prompt "半身像，角色穿着水蓝色浴衣站在夏日祭典的河边" \
  -o out_char.png
```

需要同时挂载多个概念插件时，重复传入 `--cartridge` 和 `--cartridge-scale` 即可。

### 在 ComfyUI、Mac MLX 或 OpenVINO 中使用

- **ComfyUI**：安装 `COSMOSS` 自定义节点包（不依赖特定 `transformers` 版本），使用 `COSMOSS Loader (<1 GiB)`、`COSMOSS Apply Cartridge` 和 `COSMOSS Text Encode` 节点，内置文生图与图生图示例工作流。
- **Apple Silicon Mac（MLX）**：配合导出后的 MLX 权重即可在统一内存上本地运行 8 步生图，支持概念插件。
- **Intel / AMD（OpenVINO）**：可将文本编码部分放到 CPU 或核显运行，并导出条件文件供 GPU 后端生图。

详细安装与部署步骤见 `README_DEPLOY.md`。

## 使用说明与已知限制

- **8 步极速版和 20 步版的取舍**：8 步版（`550A`、`550C`）速度更快、中文招牌和结构表现稳定，但整体上色偏亮、偏平涂；厚涂质感、暗调电影光影或复杂开放场景建议用 20 步的 `550W`。在 12 题开放场景测试中，`550W` 通过率为 `11/12 (91.67%)`，`550C` 为 `9/12 (75.00%)`，`550A` 为 `7/12 (58.33%)`。
- **冷门百科知识**：由于 2B 文本编码器参数量小于 9B，极冷门的历史器物、小众物种或罕见专有名词可能出现混淆。可以通过热插拔概念插件补全，或切换到 20 步模型。
- **图生图与编辑**：8 步模型自带的 `dataspace` 调度仅用于文生图。图生图、局部重绘、高清修复和参考图编辑需要使用 20 步基础 DiT。
- **合规使用**：请遵守适用法律法规及上游模型协议，勿用于生成违法、侵权、诽谤或误导性内容。

## 开源协议与致谢

本项目基于 Apache-2.0 协议发布（见 `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`）。

感谢以下上游开源项目与模型：
- `mossimage.cpp`（Apache-2.0）
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)（Apache-2.0）
- [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)（Apache-2.0）
- [lodestones/MOSS-Image-Base-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-Base-8-steps-dmd)
