# Liquid H6-key · Apple Silicon 离线文本编码器

**直接使用**　双击 `launch_liquid.command`，在终端输入一行提示，回车出图。默认图片位于本目录的 `outputs`。程序使用已缓存的 MLX 生成器，默认尺寸 512×512，采样 20 步、种子 42、CFG 3、shift 5。启动脚本启用 Hugging Face 离线模式。

## 这份目录里有什么

- LiquidAI LFM2.5-Encoder-230M，保留原始 safetensors，加载为 BF16。运行 MLX 实现，不执行外部模型代码。
- 三层因果解码器，12,338,189 个参数，来自 H6-key 检查点。通过 H5 的六层 Liquid 特征与静态词表计算 4096 维条件。H6 的下游监督只在训练时使用，推理时无需为编码器再加载 Refiner。
- 248,077 行的 4 位词表，含分组系数约 515 MiB。每行来自固定前缀后的单个词元，离线蒸馏自 MOSS 的 Qwen 文本路径。模型使用原版分词和 Liquid 分词，保留原模板及预先计算的十词元空条件。超出任一分词器 4,096 个词元的输入会被拒绝。实验主要验证短提示和海报，未验证超长输入。
- 自检用的 6 个 A100 样例。自检比较两套分词的编号、词表反量化、Liquid 中间层和最终输出。每次启动会核对词表、解码器、空条件、主干和分词器的摘要。
- 生成器权重另置。此包没有 9B 权重、训练语料和图像生成器。文本推理不调用 Qwen。对照实验才单独加载 Qwen。

## 命令行

在包目录内运行。启动器优先使用环境变量 `LIQUID_PYTHON` 指定的解释器、包旁的 `.venv`、已有的 Moss 环境，最后尝试系统的 `python3`。直接调用脚本时，输出路径按脚本所在目录解析。使用绝对路径可以指定外部输出。

```sh
./launch_liquid.command --self-test
./launch_liquid.command '夜晚的石巷，暖黄色的路灯，蓝色自行车靠在砖墙边。' -o outputs/street.png
./launch_liquid.command 'A blue ceramic cup on a wooden desk.' --condition outputs/cup.safetensors
./launch_liquid.command --text-file poster.json --seed 137 --steps 20 -o outputs/poster.png
```

如使用其他模型缓存，用 `--generator` 指向含有 `transformer/` 和 `vae/` 的 MLX 目录。启动器可以在常用 Hugging Face 缓存中找到 `VisualInference/MOSS-Image-SFT-MLX-8bit` 的已验证版本。单独导出条件时不用加载生成器。需要的 Python 包见 `requirements.txt`。自检和条件导出只依赖 mlx、tokenizers 和 Pillow。可用 `shasum -a 256 -c SHA256SUMS` 对照随包清单。

## 与 mossimage.cpp 接口

`--condition` 写出两个 BF16 矩阵 `positive` 和 `negative`，形状各为 [词元数, 4096]。在适用的 Linux CUDA 生成主机，仓库中的 `tools/vision_ref/sample_conditioning.py` 支持 `--conditioning-pair`。两路都会走 `conditioning_import`，不会发起 `encode_text` 请求。示例客户仍沿用该服务端 high 档的模型目录和组件文件要求。已用真实 H6 输出检查共享内存字节与协议，尚未在真实 CUDA 版 moss-server 上验证完整生成。Mac 直接生成使用 MLX，与该服务端无关。

## 版本与适用范围

- [LiquidAI/LFM2.5-Encoder-230M](https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M/tree/0b649ad0c684378b03d4d8304f7577a662ab89bc) 依原 LFM Open License v1.0 提供，见 `Liquid-LICENSE.txt`。
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/85975793d8b3d432f1b6e27f352abaa4c2a4c0d3) 提供教师与分词器，见 `MOSS-LICENSE.txt`。此包额外提供离线词表、适配器和空条件。
- Mac 实测采用 [MOSS-Image-SFT-MLX-8bit](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-8bit/tree/0ea450f1bcae3bada72f671135e7e28138ed5fa6)，独立验收使用 Base BF16。不要将验收分数直接外推到本地 SFT 生成器。当前仅支持文本与空负向，未覆盖视觉参考、其他负向条件、Core ML 或 ANE。
- 这是本地研究快照，未公开发布。主干和分词器保留原始文件。使用和对外分发前请检查上游条款以及 COCO-CN、COCO、WIT、DiffusionDB 等训练数据来源要求。
