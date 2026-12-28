# Track A (`Qwen3.5-2B`) & Track B (`v3` Architectures + `Liquid-H6` Eval Arm) Design Memo

Status: **Ready to implement upon `@coordinator` + `@theorist` alignment after v2 results land.**
Zero existing runtime files or `dist/seft_comb_colab-48c394eb94.zip` have been modified yet.

---

## 0. Critical Root-Cause Bug Found During Forensic Audit (Must Land First in v3 / 2B!)

### Bug 1 — Unmasked Bidirectional Text Refiner Pad-Contamination (`train_comb.py` & `quantize_seft.py`)
- **What happens right now**: MOSS DiT's `text_embedder` is a **2-layer unmasked bidirectional Transformer** (`F.scaled_dot_product_attention(qr, kr, vt)` with `attn_mask=None`). During v1 and v2 training (`train_comb.py:442`), `batch_size=16` randomly mixes short prompts (~40–80 tokens, especially Chinese) with long prompts (up to 384 tokens on the 31k corpus).
  - Teacher `y` pads trailing positions with `0.0` (`text_embedder.proj(0) = bias != 0`).
  - Student `final_pred` pads trailing positions with nonzero `role_mean[0] + readout(pad)`.
  - Both pass into unmasked `dit_readout.refine(...)` (`train_comb.py:284-292`, `evaluate_dev:350`, and `quantize_seft.py:153`).
- **Measured error on exact miniature replica (`_MiniTextProj`, 40 real tokens padded to 120)**:
  - Padded teacher `t_ref` vs clean unpadded inference `refine_text_once()`: **`rel_L2 = 0.4146`**!
  - **100% oracle student** (exact match on all 40 real tokens) vs padded teacher: **`rel_L2 = 0.3996`**!
  - Over 70% of training gradient (`w_refiner=1.2`, `w_kv=1.0`, `seft_28`) is corrupted by 60–85% pad-token attention — and worse for shorter **Chinese** prompts (eval factorial median `ZH=83` vs `EN=97` tokens; natural ZH even shorter).
- **Exact root-cause fix (`rel_L2: 0.4146 -> 9.30e-08`)**:
  1. Update `MultiDepthDiTReadout.refine(h_4096, valid_mask=None)` to run `text_embedder.blocks` with `attn_mask = valid_mask[:, None, None, :]` whenever `valid_mask is not None and not valid_mask.all()`. (Note: MOSS text RoPE is purely `pos = arange(S)`, strictly invariant to `S_max`, so masked batched `refine` is mathematically identical to unpadded `refine_text_once`!)
  2. Pass `batch["attention_mask"]` at every call site (`compute_step_loss`, `evaluate_dev`, `collect_paired_edit_sensitivities`).
  3. Add **length-bucketed minibatch sampling** in `train_arm` & `evaluate_dev` (eliminates ~60% padding FLOPs -> **~2x faster training** + eliminates right-padding in GDN layers too).

### Bug 2 — `RMSNorm(zeros)` Step-1 Gradient Spike on `LoopedCombV2Block.sink_init`
- `comb_encoder.py:863` initializes `sink_init = torch.zeros(1, 1, d)` and feeds it into `RMSNorm(eps=1e-6)`, causing a **40x gradient spike** on step 1 (`||grad|| = 8026` vs `198` for `randn * 0.05`). Fix: `torch.randn(1, 1, d) * 0.05`.

---

## 1. Track A: `Qwen/Qwen3.5-2B` Backbone Scaling Blueprint

### Verified Exact HuggingFace Architecture & Safetensors Audit
Fetched directly from HF API + safetensors header (`Range` byte audit):

| Property | `Qwen/Qwen3.5-0.8B` (current) | `Qwen/Qwen3.5-2B` (Track A) |
|---|---|---|
| HF Revision SHA | `2fc06364715b967f1860aea9cf38778875588b17` | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Model class / `model_type` | `Qwen3_5TextModel` (`qwen3_5_text`) | `Qwen3_5TextModel` (`qwen3_5_text`) — **identical** |
| Single shard & key prefix | `model.safetensors-00001-of-00001.safetensors` (`model.language_model.*`, 320 keys) | `model.safetensors-00001-of-00001.safetensors` (`model.language_model.*`, 320 keys) — **identical** |
| Tokenizer (`tokenizer.json`) | `vocab=248,320`, LFS SHA `5f9e4d49...` | `vocab=248,320`, LFS SHA `5f9e4d49...` — **byte-for-byte identical** (exact 1:1 MOSS-9B grid!) |
| Layers & hybrid pattern | `24L` (3:1 GDN / Full-Attn at L3,7,11,15,19,23) | `24L` (3:1 GDN / Full-Attn at L3,7,11,15,19,23) — **identical** |
| `hidden_size` / `intermediate_size` | `1024` / `3584` | `2048` / `6144` (**2x residual width, 2:1 into MOSS 4096d!**) |
| Full-Attn / GDN head dims | `8Q/2KV × 256`; `16K/16V × 128` | `8Q/2KV × 256`; `16K/16V × 128` — **identical** |
| Text-only params (24L) | `752.39M` (`254.3M` emb + `498.1M` layers) | `1,881.83M` (`508.6M` emb + `1,373.3M` layers — **2.76x layer capacity**) |
| Backbone packed INT4 (g=64) | `381.9 MiB` (`0.373 GiB`) | `954.2 MiB` (`0.932 GiB`) |
| LoRA targets (`LORA_TARGET_NAMES`) | `150` linears (`r=32: 20.45M`, `r=64: 40.89M`) | `150` linears (`r=32: 31.26M`, `r=64: 62.52M`) |
| FP32 GDN decay params | `.A_log`, `.dt_bias` | `.A_log`, `.dt_bias` — **identical** |

### Exact Parameter-Matched `Qwen3.5-2B` Head & INT4 Footprint Budgets
All configurations remain **~30%–35% smaller than `Liquid-H6-MLX` (1.54 GB = 1.43 GiB)**!

| Arm on `qwen35_2b` (`dim=2048`) | Head Config (`readout_hidden=3072`) | Added Block Params | Total Head | Total Packed INT4 (g=64) |
|---|---|---:|---:|---:|
| `v2_keep24_base` | Readout only | `0.00M` | `25.20M` | **`0.945 GiB` (`1.01 GB`)** |
| `v2_keep24_bidir2` | 2× ZeroInitBidir (`heads=16, mlp=5120`) | `96.49M` | `121.68M` | **`0.992 GiB` (`1.07 GB`)** |
| `v2_keep24_comb_v2` | LoopedCombV2 (`heads=16, op=512, sm=2048, lm=3584`) | `98.08M` | `123.28M` | **`0.999 GiB` (`1.07 GB`)** |
| + Pyramid 4-tap (`L11,15,19,23`) | Zero-init residual fusion (`+4.20M`) | `+4.20M` | `+4.20M` | **`+0.002 GiB` (`+2.1 MiB`)** |

### Clean Code Changes Planned (`comb_encoder.py`, `train_comb.py`, `colab_cli.py`)
1. Add `BACKBONE_SPECS` registry in `comb_encoder.py`:
   ```python
   BACKBONE_SPECS = {
       "qwen35_08b": {
           "repo": "Qwen/Qwen3.5-0.8B",
           "revision": "2fc06364715b967f1860aea9cf38778875588b17",
           "dim": 1024, "heads": 8, "mlp_dim": 3584, "readout_hidden": 2048,
           "bidir_mlp": 3584, "op_hidden": 384, "slot_mlp": 1536, "local_mlp": 2560,
           "num_layers": 24, "full_attn_layers": (3, 7, 11, 15, 19, 23),
       },
       "qwen35_2b": {
           "repo": "Qwen/Qwen3.5-2B",
           "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
           "dim": 2048, "heads": 16, "mlp_dim": 5120, "readout_hidden": 3072,
           "bidir_mlp": 5120, "op_hidden": 512, "slot_mlp": 2048, "local_mlp": 3584,
           "num_layers": 24, "full_attn_layers": (3, 7, 11, 15, 19, 23),
       },
   }
   ```
2. Add `backbone: str = "qwen35_08b"` to `EncoderConfig` (backwards-compatible: old v1/v2 `config.json` without `"backbone"` defaults to `"qwen35_08b"`!).
3. Generalize `load_qwen08_text_backbone` -> `load_qwen_text_backbone(backbone_name="qwen35_08b", keep_layers=24, ...)` (keeping `load_qwen08_text_backbone` as a thin alias so nothing breaks!).
4. Add `--backbone {qwen35_08b,qwen35_2b}` to `colab_cli.py train` (auto-stored in `arm/config.json`, so `eval-arms` reads `ecfg.backbone` automatically with zero extra flags!).
5. **Colab PRO 6000 (96 GB) VRAM & Runtime Estimate for `qwen35_2b`**:
   - BF16 backbone `3.76 GB` + LoRA/head optimizer `~2.4 GB` + GPU `TeacherFeatureBank` (31k corpus) `~16 GB` + `MultiDepthDiTReadout` `0.35 GB` + activations `~5 GB` = **~28 GB / 96 GB** (3.4x headroom!).
   - With length-bucketed batching, 6000 steps ≈ **16–22 min per arm**!

---

## 2. Track B: Two First-Principles v3 Architecture Candidates

### Why v1/v2 Still Have Structural Information-Theoretic Gaps
1. **Causal-vs-Bidirectional Objective Conflict + 1,024d DiT Null-Space**:
   - `Qwen3.5-9B` teacher `H_teacher [S, 4096]` is **strictly causal** ($I(H^{\text{teacher}}_t; X_{>t} \mid X_{\le t}) = 0$).
   - MOSS DiT NEVER sees raw `H_teacher` directly: `dit.text_embedder.proj` projects `4096 -> 3072` (exact **1,024d linear null-space**!), and its 2-layer bidirectional Refiner produces `Z_ref` where early tokens DO see future layout clauses.
   - Supervising with heavy `w_raw = 1.0` across ALL loop steps `t=1..T` wastes ~31% of gradient capacity fitting the 1,024d null-space AND **penalizes bidirectional/COMB heads for pre-computing future-to-past entity-layout bindings on early tokens**!
2. **Single-Layer `L23` Bottleneck**: Reading only `L23` discards sharper mid/upper lexical, numeral, and color features at full-attention checkpoints `L11, L15, L19` (before LM-head rotation at `L23`).
3. **COMB-v2 `Conv1d(k=5)` vs Clause Syntax Trade-off**: In `COMB-v2`, eliminating global attention fixed bypass collapse, but `k=5` local conv cannot span 8–16 token noun-phrase / measure-word / JSON-bbox clauses, forcing the 12 slots to absorb low-level phrase syntax instead of pure cross-clause binding!

### Candidate 1 (`v3_pyramid_dit_native`): **Full-Attention Feature Pyramid + DiT-Native Multi-Step Supervision**
Applies cleanly to BOTH `bidir2` and `comb` (and both `0.8B` and `2B`):
1. **`FullAttnPyramidTap`** (`+1.05M` at 0.8B / `+4.2M` at 2B): Captures the 4 upper `full_attention` checkpoint outputs `(L11, L15, L19, L23)` via lightweight forward hooks (`zero` extra memory for GDN layers) and fuses them with zero-init gated residual onto `h_23`:
   $$h_0 = h^{(23)} + \tanh(g_{\mathrm{pyr}}) \odot W_{\mathrm{pyr}}\!\left(\sum_{\ell \in \{11,15,19,23\}} \mathrm{softmax}(\alpha)_\ell \,\mathrm{RMSNorm}_\ell(h^{(\ell)})\right).$$
2. **Full-42L Masked DiT Readout Supervision**:
   - Probe 5 DiT layers spanning the entire 42-block stack: **`(0, 10, 21, 31, 41)`** (still `< 350 MiB` VRAM, now supervising late composition & text-rendering blocks `L31, L41`!).
   - **Refiner-Space Multi-Step Deep Supervision** (using the exact masked `refine()` fix!): supervise ALL loop steps `t=1..T` in **3072d Refiner space** (`0.5^(T-t)` weights) + final K/V across 5 DiT layers, while **annealing `w_raw`** from `1.0` (first 15% warmup) down to **`0.15`** (light gauge/norm anchor only!).
- **Falsifiable Hypothesis**: Eliminating the 40% Refiner pad bug + freeing the head from causal raw-4096d conflict + exposing `L11/L15/L19` lexical taps will yield a sharp drop in `Qwen - student` gap across BOTH `rows` anaphora (`order_flip`) and `ZH` count/color binding.

### Candidate 2 (`v3_factorized_comb`): **Light-Cone-Factorized COMB-v3 (Local-Clause Window `W=16` + Content-Seeded Sink-Slots + Ownership-Gated Write-Back)**
Parameter-matched (~`30.6M` on `0.8B`, ~`98M` on `2B`), designed to win specifically if v2 shows `COMB-v2` either under-utilizes slots on body syntax or trails `bidir2` on `ZH`/JSON:
1. **Local Sliding-Window Causal Attention (`W=16`) replacing `Conv1d(k=5)` on Token Track**:
   - Captures local bilingual noun-phrase/measure-word/JSON-item syntax cleanly (`|i - j| <= 16`, causal `j <= i` -> zero conflict with causal teacher, zero long-range bypass!).
   - Any cross-clause dependency at distance `> 16` (early entities <-> late `rows`/`named` clause <-> 7 chat suffix tokens) STILL has **strictly zero token-track bypass** and MUST flow through COMB slots (provable by unit test under `do(slot=0)`!).
2. **Content-Seeded Slots + Stabilized SINK Band**:
   - Fix `sink_init = randn * 0.05` (kills the 40× `RMSNorm(0)` gradient spike).
   - Seed `m_0` via a single competitive read from `h_0` before loop step 1 so slots start anchored to the prompt's actual entities rather than generic blank vectors.
   - Replace uncontrolled sink drift with a gentle hinge band `relu(0.20 - sink_mass) + relu(sink_mass - 0.70)` so SINK reliably absorbs filler without starving active slots.
3. **Role-Decoupled Ownership-Masked Contraction Gate**:
   - Body tokens gate write-back by `alpha_body * (1 - sink_assign_i)` so filler tokens routed to SINK receive near-zero perturbation; the 7 chat suffix tokens use a dedicated `alpha_suffix` reading freely across all $K$ active slots.
   - Optional `--causal-slot-mask` flag to directly test Causal-Light-Cone COMB vs Full-Bidirectional DiT-Native COMB!

---

## 3. Track B Bonus: `Liquid-H6` Baseline Eval Arm on Our 64-Prompt SEFT Factorial Grid

- **Asset verification**: Exact pinned `Liquid-H6` weights ALREADY exist on both:
  - Google Drive: `/content/drive/MyDrive/moss-distill/liquid-release-v1/b3650acdc942fd568547/` (`decoder.safetensors`, `release.json`) + shared `d60488a447a3399759b5/` (`lex4.safetensors`, `empty.safetensors`), plus HF `LiquidAI/LFM2.5-Encoder-230M` rev `0b649ad0c684378b03d4d8304f7577a662ab89bc`.
  - Local Mac: `/Users/hexiguan/mossimage.cpp/releases/Liquid-H6-MLX/assets/` (including `parity.safetensors` for exact CPU verification!).
- **Implementation**: ~110-line standalone module `tools/seft_comb/liquid_h6_eval.py` (no imports from frozen `tools/encoder_distill/`), hooked into `colab_cli.py eval-arms` when `"Liquid_H6"` is in `--arms`. Allows direct apples-to-apples paired McNemar / paired t-test / Walsh-Fourier gap comparison of **`Qwen-9B` vs `Liquid-H6 (1.54 GB)` vs `0.8B INT4 (0.40 GB)` vs `2B INT4 (1.07 GB)`** on the exact same 64 factorial + 12 wild prompts!
