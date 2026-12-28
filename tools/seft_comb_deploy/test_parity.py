"""End-to-End PyTorch CPU (`Qwen3_5TextModel` + `MossCombEncoder` + `quantize_seft.py`) vs
Apple Silicon MLX (`tools/seft_comb_deploy`) Parity, Protocol, and Full-Scale Benchmark Suite.

Usage (from repo root):
  PYTHONPATH=tools /Users/hexiguan/Documents/ChatGPT/Moss/.venv/bin/python \
    -m seft_comb_deploy.test_parity --benchmark-full
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TORCH_PY = "/Users/hexiguan/Idea/causal_markov_bridge/.venv/bin/python"
DEFAULT_H23_PY = str(REPO_ROOT / ".tmp/h23-env/bin/python")
DEFAULT_QWEN08_SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)


# ---------------------------------------------------------------------------
# Phase A: PyTorch Reference Generator (executed inside Torch+Transformers venv)
# ---------------------------------------------------------------------------


def _run_torch_reference_worker(work_dir: Path) -> None:
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    from seft_comb.comb_encoder import (
        MossCombEncoder,
        build_role_ids,
        default_config_for_arm,
    )
    from seft_comb.quantize_seft import (
        apply_fake_int4_quantization,
        merge_all_lora_inplace,
    )

    torch.manual_seed(2026)

    cases = [
        {
            "name": "v2_keep24_base_08b",
            "arm": "v2_keep24_base",
            "dim": 1024,
            "heads": 8,
            "mlp_dim": 1536,
            "readout_hidden": 512,
            "out_dim": 4096,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "quant_modes": ["none"],
        },
        {
            "name": "v2_keep24_bidir2_08b",
            "arm": "v2_keep24_bidir2",
            "dim": 1024,
            "heads": 8,
            "mlp_dim": 1536,
            "readout_hidden": 512,
            "out_dim": 4096,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "quant_modes": ["none", "rtn", "seft_jacobian"],
        },
        {
            "name": "v2_keep24_comb_v2_08b",
            "arm": "v2_keep24_comb_v2",
            "dim": 1024,
            "heads": 8,
            "mlp_dim": 1536,
            "readout_hidden": 512,
            "out_dim": 4096,
            "op_hidden": 128,
            "slot_mlp_dim": 512,
            "local_mlp_dim": 512,
            "num_slots": 8,
            "num_ops": 4,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "quant_modes": ["none", "rtn", "seft_jacobian"],
            "test_loops": [2, 4, 6],
            "test_ablate": True,
        },
        {
            "name": "v2_keep24_comb_v2_2b",
            "arm": "v2_keep24_comb_v2",
            "backbone": "qwen35_2b",
            "dim": 2048,
            "heads": 16,
            "mlp_dim": 2048,
            "readout_hidden": 512,
            "out_dim": 4096,
            "op_hidden": 128,
            "slot_mlp_dim": 512,
            "local_mlp_dim": 512,
            "num_slots": 8,
            "num_ops": 4,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "quant_modes": ["none", "seft_jacobian"],
            "test_loops": [4],
        },
        {
            "name": "v3_pyramid_bidir2_08b",
            "arm": "v3_pyramid_bidir2",
            "backbone": "qwen35_08b",
            "dim": 1024,
            "heads": 8,
            "mlp_dim": 1536,
            "readout_hidden": 512,
            "out_dim": 4096,
            "pyramid_taps": [0, 1, 2],
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "quant_modes": ["none", "seft_gn"],
        },
        {
            "name": "v3_pyramid_comb_08b",
            "arm": "v3_pyramid_comb",
            "backbone": "qwen35_08b",
            "dim": 1024,
            "heads": 8,
            "mlp_dim": 1536,
            "readout_hidden": 512,
            "out_dim": 4096,
            "pyramid_taps": [0, 1, 2],
            "op_hidden": 128,
            "slot_mlp_dim": 512,
            "local_mlp_dim": 512,
            "num_slots": 8,
            "num_ops": 4,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "quant_modes": ["none", "seft_gn"],
            "test_loops": [2, 4, 6],
            "test_ablate": True,
        },
        {
            "name": "v3_pyramid_comb_2b",
            "arm": "v3_pyramid_comb",
            "backbone": "qwen35_2b",
            "dim": 2048,
            "heads": 16,
            "mlp_dim": 2048,
            "readout_hidden": 512,
            "out_dim": 4096,
            "pyramid_taps": [0, 1, 2],
            "op_hidden": 128,
            "slot_mlp_dim": 512,
            "local_mlp_dim": 512,
            "num_slots": 8,
            "num_ops": 4,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "quant_modes": ["none", "seft_gn"],
            "test_loops": [4],
        },
    ]

    summary_manifest = []
    for case in cases:
        cdir = work_dir / case["name"]
        base_dir = cdir / "base_hf"
        arm_dir = cdir / "arm_ckpt"
        base_dir.mkdir(parents=True, exist_ok=True)
        arm_dir.mkdir(parents=True, exist_ok=True)

        dim = case["dim"]
        # 4 real Qwen3.5 layers = 3 GatedDeltaNet + 1 Full Attention (exact 3:1 pattern!)
        # linear_key_head_dim=128 triggers MLX's packed Metal GDN kernel too!
        text_cfg = Qwen3_5TextConfig(
            vocab_size=256,
            hidden_size=dim,
            intermediate_size=dim * 2,
            num_hidden_layers=4,
            num_attention_heads=8 if dim == 1024 else 16,
            num_key_value_heads=2 if dim == 1024 else 4,
            head_dim=256,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=4 if dim == 1024 else 8,
            linear_num_value_heads=4 if dim == 1024 else 8,
            full_attention_interval=4,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            rms_norm_eps=1e-6,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
            },
            tie_word_embeddings=True,
            use_cache=False,
        )
        backbone = Qwen3_5TextModel(text_cfg)
        # Initialize realistic non-trivial weights (norms non-zero so OffsetRMSNorm +1 is exercised!)
        with torch.no_grad():
            for name, p in backbone.named_parameters():
                if name.endswith((".A_log", ".dt_bias")):
                    p.data = torch.randn_like(p.data, dtype=torch.float32) * 0.2
                elif name.endswith("layernorm.weight") or name.endswith(("_norm.weight", "norm.weight")):
                    p.data = (torch.randn_like(p.data) * 0.05).to(torch.bfloat16)
                else:
                    p.data = (torch.randn_like(p.data) * 0.02).to(torch.bfloat16)

        # Save base HF weights under `model.language_model.*` + `config.json`
        raw_base_sd = {
            f"model.language_model.{k}": v.detach().cpu().contiguous()
            for k, v in backbone.state_dict().items()
            if not k.endswith(".inv_freq")
        }
        save_file(raw_base_sd, str(base_dir / "model.safetensors"))
        cfg_dict = {"model_type": "qwen3_5", "text_config": text_cfg.to_dict()}
        (base_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

        # Build REAL MossCombEncoder with LoRA + non-zero gates & trained head weights
        overrides = {
            "dim": dim,
            "heads": case["heads"],
            "mlp_dim": case["mlp_dim"],
            "readout_hidden": case["readout_hidden"],
            "out_dim": case["out_dim"],
            "backbone_mode": "lora",
            "lora_rank": case["lora_rank"],
            "lora_alpha": case["lora_alpha"],
        }
        for opt_k in ("op_hidden", "slot_mlp_dim", "local_mlp_dim", "num_slots", "num_ops", "pyramid_taps"):
            if opt_k in case:
                overrides[opt_k] = case[opt_k]
        ecfg = default_config_for_arm(
            case["arm"], backbone=case.get("backbone", "qwen35_08b"), **overrides
        )
        model = MossCombEncoder(ecfg, backbone)
        model.eval()

        # Populate non-zero LoRA B, non-zero residual gates, and realistic role priors so EVERY branch is active!
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_b" in name or name.endswith("writeback.o_proj.weight"):
                    p.data.normal_(0.0, 0.02)
                elif any(
                    tag in name
                    for tag in (
                        "attn_gate",
                        "ffn_gate",
                        "step_gate",
                        "local_gate",
                        "read_gate",
                        "op_gate",
                        "writeback_gate",
                        "pyramid_gate",
                        "tap_logits",
                        "order_bias",
                        "contraction_gate.fc2",
                        "out.bias",
                        "router.bias",
                    )
                ):
                    p.data.normal_(0.0, 0.3)
            model.readout.role_mean.normal_(0.0, 0.5)
            model.readout.role_scale.uniform_(0.5, 2.0)

        # Save Colab delta checkpoint (`config.json` + `best_delta.safetensors`)
        (arm_dir / "config.json").write_text(
            json.dumps({"encoder": ecfg.to_dict()}, indent=2), encoding="utf-8"
        )
        save_file(model.trainable_state_dict(), str(arm_dir / "best_delta.safetensors"))

        # Test inputs (batch=1 unpadded, seq=19 tokens: 3 prefix + 9 body + 7 suffix)
        seq_len = 19
        input_ids = torch.randint(0, 256, (1, seq_len), dtype=torch.long)
        attention_mask = torch.ones((1, seq_len), dtype=torch.bool)
        role_ids = build_role_ids(torch.tensor([seq_len], dtype=torch.long), seq_len)

        refs: dict[str, torch.Tensor] = {
            "input_ids": input_ids.to(torch.int32),
            "attention_mask": attention_mask.to(torch.int32),
            "role_ids": role_ids.to(torch.int32),
        }

        # Run merged reference under exact Colab autocast(bf16) semantics:
        # backbone weights are BF16 (via LoRALinear.merged_linear()), head weights stay FP32
        # before INT4 quantization, and forward runs with torch.autocast("cpu", bfloat16)!
        merge_all_lora_inplace(model)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(input_ids, attention_mask, role_ids)
            refs["pred_none"] = out["pred"].float().contiguous()
            for t_val in case.get("test_loops", []):
                out_t = model(input_ids, attention_mask, role_ids, num_loops=t_val)
                refs[f"pred_none_T{t_val}"] = out_t["pred"].float().contiguous()
            if case.get("test_ablate"):
                out_ab = model(
                    input_ids,
                    attention_mask,
                    role_ids,
                    intervene_slots=lambda _step, m, _a: torch.zeros_like(m),
                )
                refs["pred_none_doSlot0"] = out_ab["pred"].float().contiguous()

        # Synthetic positive sensitivities for SEFT-Jacobian / SEFT-GN INT4 parity verification
        sens_dict: dict[str, torch.Tensor] = {}
        if any(qm in ("seft_jacobian", "seft_gn") for qm in case["quant_modes"]):
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    # High dynamic range sensitivity (1e-4 .. 1e2) so SEFT differs sharply from RTN!
                    s_w = torch.exp(torch.randn_like(mod.weight, dtype=torch.float32) * 3.0)
                    sens_dict[f"{name}.weight"] = s_w.contiguous()
            save_file(sens_dict, str(cdir / "sensitivities.safetensors"))
            # Also verify auto-discovery of `sensitivities_seft_gn.safetensors` inside arm_ckpt!
            if "seft_gn" in case["quant_modes"]:
                save_file(sens_dict, str(arm_dir / "sensitivities_seft_gn.safetensors"))

        # Quantized PyTorch references (RTN, SEFT-Jacobian, SEFT-GN INT4 via exact `quantize_seft.py`)
        # Note: quantize ONLY layers where cols % 64 == 0 to match MLX QuantizedLinear eligibility
        for qm in case["quant_modes"]:
            if qm == "none":
                continue
            import copy

            q_model = copy.deepcopy(model)
            # Save tiny ineligible layers before apply_fake_int4_quantization so comparison is apples-to-apples
            tiny_backup = {
                name: mod.weight.detach().clone()
                for name, mod in q_model.named_modules()
                if isinstance(mod, torch.nn.Linear) and mod.weight.shape[1] % 64 != 0
            }
            # Check whether quantize_seft.py already has keep_readout_fp16 support
            import inspect

            q_kwargs: dict[str, Any] = dict(
                method=qm,
                sensitivities=sens_dict if qm in ("seft_jacobian", "seft_gn") else None,
                group_size=64,
                quantize_embeddings=True,
            )
            if "keep_readout_fp16" in inspect.signature(apply_fake_int4_quantization).parameters:
                q_kwargs["keep_readout_fp16"] = True
            q_stats = apply_fake_int4_quantization(q_model, **q_kwargs)
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                for name, mod in q_model.named_modules():
                    if name in tiny_backup:
                        mod.weight.copy_(tiny_backup[name])
                out_q = q_model(input_ids, attention_mask, role_ids)
                refs[f"pred_{qm}"] = out_q["pred"].float().contiguous()
            (cdir / f"torch_qstats_{qm}.json").write_text(json.dumps(q_stats, indent=2))

        save_file(refs, str(cdir / "torch_refs.safetensors"))
        summary_manifest.append(case)

    (work_dir / "cases.json").write_text(json.dumps(summary_manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase B: MLX Exporter + Parity Verification + Protocol Test + Full Benchmark
# ---------------------------------------------------------------------------


def _parity_metrics(a_np, b_np) -> dict[str, float]:
    import numpy as np

    a = np.asarray(a_np, dtype=np.float64).reshape(-1)
    b = np.asarray(b_np, dtype=np.float64).reshape(-1)
    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(b), 1e-12))
    cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    return {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos}


def _verify_parity_cases(work_dir: Path, h23_python: str) -> list[dict[str, Any]]:
    import mlx.core as mx
    import numpy as np

    from .export_mlx import export_bundle
    from .mlx_encoder import SeftCombMLXEncoder
    from .run_local import export_conditioning_pair

    cases = json.loads((work_dir / "cases.json").read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []

    for case in cases:
        cdir = work_dir / case["name"]
        refs = mx.load(str(cdir / "torch_refs.safetensors"))
        input_ids = refs["input_ids"]
        attn_mask = refs["attention_mask"].astype(mx.bool_)
        role_ids = refs["role_ids"]

        for qm in case["quant_modes"]:
            out_bundle = cdir / f"mlx_bundle_{qm}"
            # For seft_gn, test auto-discovery of `sensitivities_seft_gn.safetensors` inside arm_ckpt!
            sens_path = (cdir / "sensitivities.safetensors") if qm == "seft_jacobian" else None
            manifest = export_bundle(
                base_model=cdir / "base_hf",
                arm_dir=cdir / "arm_ckpt",
                output_dir=out_bundle,
                quantize=qm,
                sensitivities_path=sens_path,
                group_size=64,
                quantize_embeddings=True,
                keep_readout_fp16=True,
                head_dtype="bf16",
            )
            if qm != "none":
                bad_ro = [m for m in manifest["quantization"]["quantized_modules"] if m.startswith("readout.")]
                if bad_ro:
                    raise AssertionError(f"readout.* must stay FP16/BF16 when keep_readout_fp16=True, got {bad_ro}")
            enc = SeftCombMLXEncoder(out_bundle, verify_sha=True)
            pred_mlx, diags = enc.encode_ids(
                input_ids,
                attn_mask,
                role_ids,
                collect_diag=(case["arm"] in ("v2_keep24_comb_v2", "v3_pyramid_comb")),
                output_dtype=mx.float32,
            )
            ref_np = np.array(refs[f"pred_{qm}"].astype(mx.float32))
            mlx_np = np.array(pred_mlx.astype(mx.float32))
            metrics = _parity_metrics(mlx_np, ref_np)

            row = {
                "case": case["name"],
                "quant": qm,
                "lora_merged": manifest["merge"]["lora_merged"],
                "quantized_layers": manifest["quantization"]["quantized_count"],
                "seft_layers": manifest["quantization"]["seft_layers"],
                **metrics,
            }
            results.append(row)
            print(
                f"PARITY {case['name']:24s} [{qm:13s}] | "
                f"cos={metrics['cos']:.6f} rel_l2={metrics['rel_l2']:.5f} max_abs={metrics['max_abs']:.5f} "
                f"(lora={row['lora_merged']}, q={row['quantized_layers']}, seft={row['seft_layers']})",
                flush=True,
            )
            if metrics["cos"] < 0.9999 or metrics["rel_l2"] > 0.015:
                raise AssertionError(f"Parity threshold failed on {row}")

            # Verify T-sweep & do(slot=0) causal intervention hook on unquantized COMB-v2
            if qm == "none":
                for t_val in case.get("test_loops", []):
                    p_t, _ = enc.encode_ids(
                        input_ids, attn_mask, role_ids, num_loops=t_val, output_dtype=mx.float32
                    )
                    m_t = _parity_metrics(
                        np.array(p_t.astype(mx.float32)),
                        np.array(refs[f"pred_none_T{t_val}"].astype(mx.float32)),
                    )
                    print(
                        f"  LOOP T={t_val}: cos={m_t['cos']:.6f} rel_l2={m_t['rel_l2']:.5f} max_abs={m_t['max_abs']:.5f}",
                        flush=True,
                    )
                    if m_t["cos"] < 0.9999:
                        raise AssertionError(f"Loop T={t_val} parity failed: {m_t}")
                if case.get("test_ablate"):
                    p_ab, _ = enc.encode_ids(
                        input_ids,
                        attn_mask,
                        role_ids,
                        intervene_slots=lambda _step, m, _a: mx.zeros_like(m),
                        output_dtype=mx.float32,
                    )
                    m_ab = _parity_metrics(
                        np.array(p_ab.astype(mx.float32)),
                        np.array(refs["pred_none_doSlot0"].astype(mx.float32)),
                    )
                    print(
                        f"  do(slot=0): cos={m_ab['cos']:.6f} rel_l2={m_ab['rel_l2']:.5f} max_abs={m_ab['max_abs']:.5f}",
                        flush=True,
                    )
                    if m_ab["cos"] < 0.9999:
                        raise AssertionError(f"do(slot=0) parity failed: {m_ab}")

                # Verify moss-server `conditioning_import` pair protocol using tools/vision_ref/test_conditioning_pair.py
                if case["name"] == "v2_keep24_comb_v2_08b":
                    pair_path = cdir / "cond_pair.safetensors"
                    json_path = cdir / "cond_pair.json"
                    neg_ids = input_ids[:, :10]
                    neg_pred, _ = enc.encode_ids(neg_ids, output_dtype=mx.bfloat16)
                    pos_pred, _ = enc.encode_ids(input_ids, attn_mask, role_ids, output_dtype=mx.bfloat16)
                    export_conditioning_pair(
                        pair_path,
                        pos_pred,
                        neg_pred,
                        json_path=json_path,
                        prompt="synthetic parity prompt",
                        meta={"arm": case["arm"]},
                    )
                    if Path(h23_python).is_file():
                        proc = subprocess.run(
                            [
                                h23_python,
                                str(REPO_ROOT / "tools/vision_ref/test_conditioning_pair.py"),
                                "--file",
                                str(pair_path),
                            ],
                            capture_output=True,
                            text=True,
                            check=True,
                        )
                        print(f"  PROTOCOL_TEST (test_conditioning_pair.py): PASS ({proc.stdout.strip()})", flush=True)

            del enc
            gc.collect()
            mx.clear_cache()

    return results


def _benchmark_full_scale_mlx(work_dir: Path) -> list[dict[str, Any]]:
    """Construct full 24-layer Qwen3.5-0.8B (753M) and Qwen3.5-2B (~1.9B) INT4 MLX bundles
    using the real Qwen3.5 tokenizer and measure exact disk size, load time, GPU memory,
    and warm per-prompt encoding latency on this Apple Silicon GPU!
    """
    import mlx.core as mx
    import mlx.nn as nn

    from .mlx_encoder import SeftCombMLXModel, sha256_file
    from .quant_mlx import apply_quantized_modules
    from .run_local import run_benchmark

    tok_src = DEFAULT_QWEN08_SNAP / "tokenizer.json"
    if not tok_src.is_file():
        print("Skipping full-scale benchmark: local Qwen3.5 tokenizer.json not found", flush=True)
        return []

    qwen08_cfg = json.loads((DEFAULT_QWEN08_SNAP / "config.json").read_text(encoding="utf-8"))["text_config"]
    qwen2b_cfg = dict(qwen08_cfg)
    qwen2b_cfg.update(
        {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
        }
    )

    specs = [
        (
            "full24_08b_base_int4",
            qwen08_cfg,
            {
                "arm": "v2_keep24_base",
                "dim": 1024,
                "out_dim": 4096,
                "heads": 8,
                "mlp_dim": 3584,
                "readout_hidden": 2048,
                "keep_layers": 24,
                "default_loops": 4,
            },
        ),
        (
            "full24_08b_bidir2_int4",
            qwen08_cfg,
            {
                "arm": "v2_keep24_bidir2",
                "dim": 1024,
                "out_dim": 4096,
                "heads": 8,
                "mlp_dim": 3584,
                "readout_hidden": 2048,
                "keep_layers": 24,
                "bidir_depth": 2,
                "default_loops": 4,
            },
        ),
        (
            "full24_08b_comb_v2_int4",
            qwen08_cfg,
            {
                "arm": "v2_keep24_comb_v2",
                "dim": 1024,
                "out_dim": 4096,
                "heads": 8,
                "mlp_dim": 3584,
                "readout_hidden": 2048,
                "keep_layers": 24,
                "num_slots": 12,
                "num_ops": 4,
                "op_hidden": 384,
                "slot_mlp_dim": 1536,
                "local_mlp_dim": 2560,
                "conv_kernel": 5,
                "default_loops": 4,
            },
        ),
        (
            "full24_08b_v3_pyr_bidir2_int4",
            qwen08_cfg,
            {
                "arm": "v3_pyramid_bidir2",
                "backbone": "qwen35_08b",
                "dim": 1024,
                "out_dim": 4096,
                "heads": 8,
                "mlp_dim": 3584,
                "readout_hidden": 2048,
                "keep_layers": 24,
                "bidir_depth": 2,
                "pyramid_taps": [11, 15, 19],
                "default_loops": 4,
            },
        ),
        (
            "full24_08b_v3_pyr_comb_int4",
            qwen08_cfg,
            {
                "arm": "v3_pyramid_comb",
                "backbone": "qwen35_08b",
                "dim": 1024,
                "out_dim": 4096,
                "heads": 8,
                "mlp_dim": 3584,
                "readout_hidden": 2048,
                "keep_layers": 24,
                "num_slots": 12,
                "num_ops": 4,
                "op_hidden": 384,
                "slot_mlp_dim": 1536,
                "local_mlp_dim": 2560,
                "conv_kernel": 5,
                "pyramid_taps": [11, 15, 19],
                "default_loops": 4,
            },
        ),
        (
            "full24_2b_v3_pyr_bidir2_int4",
            qwen2b_cfg,
            {
                "arm": "v3_pyramid_bidir2",
                "backbone": "qwen35_2b",
                "dim": 2048,
                "out_dim": 4096,
                "heads": 16,
                "mlp_dim": 5120,
                "readout_hidden": 3072,
                "keep_layers": 24,
                "bidir_depth": 2,
                "pyramid_taps": [11, 15, 19],
                "default_loops": 4,
            },
        ),
        (
            "full24_2b_v3_pyr_comb_int4",
            qwen2b_cfg,
            {
                "arm": "v3_pyramid_comb",
                "backbone": "qwen35_2b",
                "dim": 2048,
                "out_dim": 4096,
                "heads": 16,
                "mlp_dim": 5120,
                "readout_hidden": 3072,
                "keep_layers": 24,
                "num_slots": 12,
                "num_ops": 4,
                "op_hidden": 512,
                "slot_mlp_dim": 2048,
                "local_mlp_dim": 3584,
                "conv_kernel": 5,
                "pyramid_taps": [11, 15, 19],
                "default_loops": 4,
            },
        ),
    ]

    reports = []
    for name, tcfg, ecfg in specs:
        bdir = work_dir / name
        bdir.mkdir(parents=True, exist_ok=True)
        model = SeftCombMLXModel(tcfg, ecfg)

        # Quantize every eligible Linear (skipping readout.* per keep_readout_fp16=True!) + large Embedding
        q_mods = []
        for path, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and (not path.startswith("readout.")) and mod.weight.shape[1] % 64 == 0:
                q_mods.append(path)
            elif isinstance(mod, nn.Embedding) and mod.weight.size > 100_000 and mod.weight.shape[1] % 64 == 0:
                q_mods.append(path)
        apply_quantized_modules(model, q_mods, group_size=64, bits=4, mode="affine", embed_dtype=mx.bfloat16)

        # Materialize compact realistic BF16/FP16/FP32/U32 weights cleanly
        from mlx.utils import tree_flatten

        flat = {}
        for k, v in tree_flatten(model.parameters()):
            if k.endswith((".scales", ".biases")):
                flat[k] = mx.full(v.shape, 0.005 if k.endswith(".scales") else -0.04, dtype=mx.float16)
            elif v.dtype == mx.uint32:
                flat[k] = mx.full(v.shape, 0x88888888, dtype=mx.uint32)
            elif k.endswith((".A_log", ".dt_bias", "role_mean", "role_scale", ".pos_freq", ".logit_scale", ".ownership_scale")) or (
                k == "backbone.norm.weight"
                or (k.startswith("backbone.") and k.endswith((".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight")))
            ):
                flat[k] = mx.ones(v.shape, dtype=mx.float32) * (0.0 if k.endswith((".A_log", ".dt_bias", "role_mean")) else 1.0)
            else:
                flat[k] = mx.zeros(v.shape, dtype=mx.bfloat16)
        mx.eval(flat)
        mx.save_safetensors(str(bdir / "model.safetensors"), flat)
        del flat, model
        gc.collect()
        mx.clear_cache()

        import shutil

        shutil.copy2(tok_src, bdir / "tokenizer.json")
        # Include 80KB empty_negative.safetensors (exact production deployment layout)
        mx.save_safetensors(str(bdir / "empty_negative.safetensors"), {"text": mx.zeros((10, 4096), dtype=mx.bfloat16)})

        manifest = {
            "format": "seft-comb-mlx-v1",
            "text_config": tcfg,
            "encoder": ecfg,
            "quantization": {
                "method": "seft_jacobian",
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "quantized_modules": sorted(q_mods),
            },
            "files": {
                "model.safetensors": sha256_file(bdir / "model.safetensors"),
                "tokenizer.json": sha256_file(bdir / "tokenizer.json"),
                "empty_negative.safetensors": sha256_file(bdir / "empty_negative.safetensors"),
            },
        }
        (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        rep = run_benchmark(bdir)
        reports.append(rep)
        print(
            f"BENCH {name:26s} | disk={rep['disk_mb']:6.1f} MiB ({rep['disk_gib']:.3f} GiB, "
            f"{rep['vs_liquid_h6']['disk_ratio']:.2f}x H6) | load={rep['load_s']:.3f}s | "
            f"encode={rep['mean_encode_ms']:5.1f} ms | active={rep['active_gib']:.3f} GiB "
            f"peak={rep['infer_peak_gib']:.3f} GiB",
            flush=True,
        )
        # Clean up large temporary safetensors immediately to keep /tmp tidy
        (bdir / "model.safetensors").unlink(missing_ok=True)
        gc.collect()
        mx.clear_cache()

    return reports


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="PyTorch vs MLX Parity & Full-Scale Benchmark Suite")
    p.add_argument("--torch-worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--torch-python", default=DEFAULT_TORCH_PY)
    p.add_argument("--h23-python", default=DEFAULT_H23_PY)
    p.add_argument("--benchmark-full", action="store_true")
    a = p.parse_args(argv)

    if a.torch_worker is not None:
        _run_torch_reference_worker(a.torch_worker)
        return

    with tempfile.TemporaryDirectory(prefix="seft_comb_mlx_parity_") as td:
        work_dir = Path(td)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "tools")
        print(f"Step 1: Generating PyTorch HF Qwen3_5TextModel + MossCombEncoder references via {a.torch_python}...", flush=True)
        subprocess.run(
            [a.torch_python, str(Path(__file__).resolve()), "--torch-worker", str(work_dir)],
            env=env,
            check=True,
        )
        print("Step 2: Exporting to MLX (BF16 / RTN-INT4 / SEFT-Jacobian-INT4) & verifying numerical parity...", flush=True)
        parity_results = _verify_parity_cases(work_dir, a.h23_python)

        bench_results = []
        if a.benchmark_full:
            print("Step 3: Benchmarking full 24-layer Qwen3.5-0.8B & 2B INT4 MLX runtime on Apple Silicon...", flush=True)
            bench_results = _benchmark_full_scale_mlx(work_dir)

        print(
            f"\nALL TESTS PASSED ({len(parity_results)} parity configs verified, "
            f"{len(bench_results)} full-scale benchmarks completed)!",
            flush=True,
        )


if __name__ == "__main__":
    main()
