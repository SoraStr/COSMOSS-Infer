# SEFT-COMB MOSS-Image Colab 实验运行指南

本包 (`seft_comb_colab.zip`) 包含完整、自包含的两阶段流水线：
1. **SEFT 12–13 分数因子评测 + 4×–7× 批渲染 MOSS-Image 管线**（64 条 Resolution-V 正交双语绑定/布局题 + 12 条自然/海报对照题；自动校验批渲染与 `batch=1` 数值等价性，输出精确的 **1 阶词义 vs 2 阶绑定交互 vs ≥3 阶残差** Walsh-Fourier 频谱）。
2. **`Qwen3.5-0.8B` (L0–L19) + Looped Dual-Track COMB 编码器 5 臂消融训练 + SEFT 17–18 干预感知 INT4 量化对比**。

---

## 0. 上传与环境准备（挂载 Google Drive）

将本地生成的 `tools/seft_comb/dist/seft_comb_colab.zip` 上传到 Google Drive：
`/content/drive/MyDrive/moss-distill/runtime/seft_comb_colab.zip`（或直接拖进 `/content/`）。

在 Colab 终端执行（A100 推荐 `--dit-batch 12`，L4 推荐 `--dit-batch 8`）：

```bash
cd /content
ZIP=/content/drive/MyDrive/moss-distill/runtime/seft_comb_colab.zip
cp "$ZIP" /content/seft_comb_colab.zip
python3 -u /content/seft_comb_colab.zip --help
```

*(可选：如尚未在当前运行时安装 `causal-conv1d` / `flash-linear-attention`，沿用原有 `colab_runtime.py setup` 即可；不装也能直接跑，只是 Qwen3.5 线性注意力略慢。)*

---

## 1. Phase 1：先跑 9B 教师基线（验证 4×–7× 批渲染 + 拿到 1阶/2阶教师基准频谱）

只需 **~40–60 秒生图 + ~2 分钟 VLM 评判**（76 张图）：

```bash
python3 -u /content/seft_comb_colab.zip phase1-baseline \
  --drive-root /content/drive/MyDrive/moss-distill \
  --families 0 \
  --seeds 13711 \
  --dit-batch 8 \
  --vae-batch 4 \
  --judge-batch 24
```

**你会立刻看到：**
- `PARITY_OK`: 混合长度批渲染 vs 官方 `batch=1` 的 `rel_l2`、`cosine` 与实测加速比；
- `Qwen` 在 64 条正交题 + 12 条自然/海报题上的完整指标；
- `Qwen` 的 **SEFT 12–13 1 阶 vs 2 阶 Walsh-Fourier 频谱**（直接看见 9B 自己在 `layout_form`、`order_flip × layout_form`、`lang × title_banner` 上哪里掉分）；
- 结果归档至 `/content/seft-comb-phase1-baseline.zip` 并自动备份到 Drive `moss-distill/seft-comb/`。

---

## 2. Phase 2：构建精确等长 Qwen3.5-9B 教师缓存（约 2–3 分钟）

复用 Drive 里已有的 `h1a-corpus`（自动抽取 12,000 条自然中英 prompt）+ 自动生成 600 组训练 / 80 组验证 **真·跨场景 SEFT-28 编辑四元组**（严格防火墙确保与全部 1,024+12 条评测题零重叠），并用**精确等长分桶**提取 9B 隐状态（避免 Qwen3.5 GDN padding 污染）：

```bash
python3 -u /content/seft_comb_colab.zip prepare-cache \
  --drive-root /content/drive/MyDrive/moss-distill \
  --max-nat-train 12000 \
  --max-nat-dev 600 \
  --train-quads 600 \
  --dev-quads 80 \
  --extract-batch 16
```

---

## 3. Phase 3：训练 `Qwen3.5-0.8B` + Looped COMB 消融臂

建议先跑核心 3 臂快速验证（`arm0_full24` 基线 vs `arm2_loop_bidir` 循环双向 vs `arm4_loop_comb_seft` 循环双轨 COMB + SEFT-28），每臂 ~2400 步（A100 上约 10–15 分钟/臂；每完成一臂自动备份轻量 `best_delta.safetensors` 到 Drive，断线不丢进度！）：

```bash
python3 -u /content/seft_comb_colab.zip train \
  --drive-root /content/drive/MyDrive/moss-distill \
  --arms arm0_full24 arm2_loop_bidir arm4_loop_comb_seft \
  --steps 2400 \
  --batch-size 16 \
  --quad-batch 4 \
  --backbone-mode lora \
  --lora-rank 32 \
  --eval-every 300
```

如需补齐完整 5 臂对照（补跑 `arm1_bidir4` 和 `arm3_loop_comb`）：

```bash
python3 -u /content/seft_comb_colab.zip train \
  --drive-root /content/drive/MyDrive/moss-distill \
  --arms arm1_bidir4 arm3_loop_comb \
  --steps 2400 \
  --batch-size 16 \
  --quad-batch 4 \
  --backbone-mode lora \
  --lora-rank 32 \
  --eval-every 300
```

*(每臂训练结束后会自动在验证集上跑一次 `T ∈ {1, 2, 4, 6, 8}` 的零步号外推扫描！)*

---

## 4. Phase 4：全量批渲染生图评测 + 测试时 $T$ 扩展 + `do(slot=0)` 因果消融 + SEFT INT4 量化对比

一次性在 64 条 SEFT-13 正交题 + 12 条自然/海报题上对比：
- `Qwen`（9B 教师）vs 各训练臂；
- `arm4_loop_comb_seft` 的测试时循环扩展（`T=2, 4, 6`）；
- `do(slot=0)` 槽位清零干预（直接检验 COMB 槽位是否是真因果而非摆设）；
- `rtn` vs `seft_jacobian` **INT4（~0.39 GB！）** 量化生图对比：

```bash
python3 -u /content/seft_comb_colab.zip eval-arms \
  --drive-root /content/drive/MyDrive/moss-distill \
  --eval-name eval_main \
  --arms Qwen arm0_full24 arm2_loop_bidir arm4_loop_comb_seft \
  --families 0 \
  --seeds 13711 \
  --eval-loops 4 \
  --loop-sweep 2 6 \
  --sweep-arms arm4_loop_comb_seft \
  --do-slot-ablation \
  --quantize-arms arm4_loop_comb_seft \
  --quant-methods rtn seft_jacobian \
  --dit-batch 8 \
  --vae-batch 4 \
  --judge-batch 24
```

跑完后把 `/content/seft-comb-phase1-baseline.zip`、`/content/seft-comb-train-logs.zip` 或 `/content/seft-comb-eval_main.zip` 下载回传给我即可做完整审计与下一轮迭代！
