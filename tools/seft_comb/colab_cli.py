"""Unified Colab CLI for SEFT 12-13 Factorial Evaluation, Batched MOSS Rendering,
Qwen3.5-0.8B + Looped Dual-Track COMB Training, and SEFT 17-18 INT4 Calibration.

Designed to run cleanly on Google Colab (A100 / L4 / H100) via:
    python3 -u seft_comb_colab.zip phase1-baseline --drive-root /content/drive/MyDrive/moss-distill
    python3 -u seft_comb_colab.zip prepare-cache   --drive-root /content/drive/MyDrive/moss-distill
    python3 -u seft_comb_colab.zip train           --arms arm0_full24 arm1_bidir4 arm2_loop_bidir arm3_loop_comb arm4_loop_comb_seft
    python3 -u seft_comb_colab.zip eval-arms       --arms Qwen arm0_full24 arm1_bidir4 arm2_loop_bidir arm3_loop_comb arm4_loop_comb_seft
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .batched_render import (
    DEFAULT_DMD_REPO,
    DEFAULT_SETTINGS,
    atomic_write,
    load_and_apply_dmd_bundle,
    load_moss_component,
    load_pinned_pipeline_module,
    render_jobs_batched,
    sha256_file,
    write_json,
)
from .comb_encoder import (
    VALID_ARMS,
    VALID_BACKBONES,
    EncoderConfig,
    MossCombEncoder,
    build_role_ids,
    load_qwen_text_backbone,
)
from .factorial_eval import (
    analyze_arms_comparison,
    build_factorial_roster,
    build_hard_wild_roster,
    build_wild_sanity_roster,
    format_spectrum_summary,
    select_minimax_probe_menu,
)
from .liquid_h6_eval import encode_liquid_h6_for_rows
from .quantize_seft import (
    VALID_MIXED_PROFILES,
    VALID_QAT_MODES,
    apply_fake_int4_quantization,
    apply_hadamard_mlp_rotation,
    calibrate_and_apply_awq_mlp_smoothing,
    collect_output_edit_gn_sensitivities,
    collect_paired_edit_sensitivities,
    select_balanced_calib_quads,
)
from .seft_data import (
    CanonicalPairBank,
    TeacherFeatureBank,
    build_or_load_canonical_pair_cache,
    build_or_load_teacher_cache,
    extract_teacher_states_same_length,
    load_moss_teacher_encoder,
    load_moss_teacher_tokenizer,
    tokenize_moss_prompts,
)
from .train_comb import (
    MultiDepthDiTReadout,
    TrainConfig,
    build_multidepth_readout,
    calibrate_dit_probe_fisher,
    run_canonical_super_distillation,
    run_dit_velocity_distillation,
    run_ste_qat_phase,
    train_arm,
)
from .vlm_judge import evaluate_render_dir


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _gpu_capabilities() -> tuple[bool, int, int, float]:
    """Return (is_blackwell, major, minor, vram_gb) for active CUDA device."""
    if not torch.cuda.is_available():
        return False, 0, 0, 0.0
    props = torch.cuda.get_device_properties(0)
    major, minor = int(props.major), int(props.minor)
    vram_gb = float(props.total_memory) / (2**30)
    return major >= 10, major, minor, vram_gb


def _configure_cuda_accel(enable_tf32: bool = True) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = enable_tf32
        torch.backends.cudnn.allow_tf32 = enable_tf32
        torch.backends.cudnn.benchmark = True
        if enable_tf32:
            torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(True)
        is_bw, major, minor, vram_gb = _gpu_capabilities()
        if major >= 9 and hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        if is_bw:
            print(
                f"BLACKWELL_ACCEL: sm{major}{minor} ({vram_gb:.1f} GiB) -> "
                f"cudnn_sdp=True, bf16_fast_red=True, tf32={enable_tf32}",
                flush=True,
            )


def _resolve_cache_device(
    mode: str,
    cache_dir: Path | None = None,
    *,
    max_gpu_gib: float = 32.0,
) -> str:
    if mode in ("cpu", "cuda"):
        return mode
    # Auto: place TeacherFeatureBank directly on GPU VRAM on >=85 GiB cards
    # (RTX PRO 6000 Blackwell 96 GB) when its size fits comfortably under `max_gpu_gib`,
    # keeping 80 GB A100 or very large v6.5 caches safely on pinned CPU RAM.
    _, _, _, vram_gb = _gpu_capabilities()
    if vram_gb >= 85.0:
        if cache_dir is not None:
            feat_path = cache_dir / "teacher_y.safetensors"
            if feat_path.is_file():
                size_gib = feat_path.stat().st_size / (2**30)
                if size_gib > max_gpu_gib:
                    print(
                        f"TEACHER_BANK_AUTO_CPU: {feat_path.name} is {size_gib:.1f} GiB > "
                        f"{max_gpu_gib:.0f} GiB cap -> keeping on CPU RAM",
                        flush=True,
                    )
                    return "cpu"
        return "cpu" if max_gpu_gib <= 0 else "cuda"
    return "cpu"


def _resolve_eval_batches(dit_batch: int, vae_batch: int, judge_batch: int) -> tuple[int, int, int]:
    """Auto-scale render/judge batch sizes on 96 GiB Blackwell GPUs when set to 0."""
    is_bw, _, _, vram_gb = _gpu_capabilities()
    big_bw = is_bw and vram_gb >= 85.0
    eff_dit = dit_batch if dit_batch > 0 else (16 if big_bw else 8)
    eff_vae = vae_batch if vae_batch > 0 else (8 if big_bw else 4)
    eff_judge = judge_batch if judge_batch > 0 else (48 if big_bw else 24)
    return eff_dit, eff_vae, eff_judge


def _runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        is_bw, major, minor, vram_gb = _gpu_capabilities()
        info["gpu"] = torch.cuda.get_device_name(0)
        info["sm_cap"] = f"sm{major}{minor}"
        info["is_blackwell"] = is_bw
        info["vram_gb"] = round(vram_gb, 2)
        if hasattr(torch.backends.cuda, "cudnn_sdp_enabled"):
            info["cudnn_sdp"] = bool(torch.backends.cuda.cudnn_sdp_enabled())
    return info


def _build_eval_rows(
    families: list[int],
    include_wild: bool = True,
    include_hard_wild: bool = False,
    full_256: bool = False,
):
    rows = build_factorial_roster(families=tuple(families), full_256=full_256)
    if include_wild:
        rows = rows + build_wild_sanity_roster()
    if include_hard_wild:
        rows = rows + build_hard_wild_roster()
    return rows


@torch.no_grad()
def _encode_teacher_for_rows(
    rows: list[dict[str, Any]],
    cache_path: Path,
    *,
    batch_size: int = 1,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Encode eval rows + empty negative with Qwen3.5-9B teacher (cached to disk).
    Defaults to batch_size=1 for exact bit-fidelity with official MOSSImagePipeline.encode_prompt.
    """
    prompts = [r["prompt"] for r in rows]
    sig = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()[:16]
    file_path = cache_path / f"teacher_eval_{sig}.safetensors"
    if file_path.is_file():
        sd = load_file(str(file_path), device="cpu")
        if all(r["id"] in sd for r in rows) and "__negative__" in sd:
            print(f"EVAL_TEACHER_CACHE_HIT: {file_path}", flush=True)
            return {r["id"]: sd[r["id"]] for r in rows}, sd["__negative__"]

    tok = load_moss_teacher_tokenizer()
    all_ids = tokenize_moss_prompts(tok, prompts + [""])
    teacher = load_moss_teacher_encoder("cuda")
    states = extract_teacher_states_same_length(
        teacher, all_ids, batch_size=batch_size, verify_parity=(batch_size > 1)
    )
    del teacher
    _cleanup_gpu()

    sd = {r["id"]: states[i] for i, r in enumerate(rows)}
    sd["__negative__"] = states[-1]
    cache_path.mkdir(parents=True, exist_ok=True)
    atomic_write(file_path, lambda p: save_file(sd, str(p)))
    return {r["id"]: sd[r["id"]] for r in rows}, sd["__negative__"]


def _load_encoder_config_from_doc(cfg_raw: dict[str, Any]) -> EncoderConfig:
    enc_dict = dict(cfg_raw["encoder"] if "encoder" in cfg_raw else cfg_raw)
    for k in ("pyramid_taps", "interleaved_layers"):
        if k in enc_dict and isinstance(enc_dict[k], list):
            enc_dict[k] = tuple(enc_dict[k])
    return EncoderConfig(**enc_dict)


@torch.no_grad()
def _encode_student_for_rows(
    rows: list[dict[str, Any]],
    arm_dir: Path,
    *,
    num_loops: int | None = None,
    quantize_mode: str | None = None,
    calib_bank: TeacherFeatureBank | None = None,
    dit_readout=None,
    ablate_slots: bool = False,
    batch_size: int = 16,
    save_sensitivities_path: Path | None = None,
    save_awq_scales_path: Path | None = None,
    keep_readout_fp16: bool = True,
    mixed_precision: str = "none",
    hadamard_block: int = 256,
    hadamard_seed: int = 202606,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load trained arm checkpoint, optionally apply AWQ/Hadamard/SEFT INT4/INT8 quantization or do(slot=0),
    and encode all eval prompts to [S_i, 4096] BF16 on CPU.
    """
    cfg_raw = json.loads((arm_dir / "config.json").read_text(encoding="utf-8"))
    ecfg = _load_encoder_config_from_doc(cfg_raw)
    backbone = load_qwen_text_backbone(
        backbone=ecfg.backbone, keep_layers=ecfg.keep_layers, device="cuda"
    )
    model = MossCombEncoder(ecfg, backbone).to("cuda")
    delta_sd = load_file(str(arm_dir / "best_delta.safetensors"), device="cuda")
    model.load_trainable_state_dict(delta_sd)
    model.eval()

    qat_cfg = cfg_raw.get("qat")
    canon_cfg = cfg_raw.get("canon_distill") if isinstance(cfg_raw.get("canon_distill"), dict) else {}
    eff_emit_plan = bool(canon_cfg.get("emit_plan_tokens", False) and model.plan_tokens is not None)
    eff_time_adp = bool(canon_cfg.get("use_time_adapter", False) and model.time_adapter is not None)
    eff_quant = quantize_mode
    eff_mixed = mixed_precision
    eff_keep_ro = keep_readout_fp16
    eff_group = 64
    eff_q_emb = True
    if eff_quant is None and isinstance(qat_cfg, dict):
        # Auto-apply exact bit-accurate INT4/INT8 dequantization matching QAT training!
        eff_quant = "rtn"
        eff_mixed = str(qat_cfg.get("mixed_precision", "attn_head_int8"))
        eff_keep_ro = bool(qat_cfg.get("keep_readout_fp16", True))
        eff_group = int(qat_cfg.get("group_size", 64))
        eff_q_emb = bool(qat_cfg.get("quantize_embeddings", True))

    extra_meta: dict[str, Any] = {
        "arm_tag": arm_dir.name,
        "arm": ecfg.arm,
        "backbone": ecfg.backbone,
        "num_loops": num_loops if (num_loops is not None and ecfg.is_looped) else ecfg.default_loops,
        "quantize": eff_quant,
        "mixed_precision": eff_mixed,
        "is_qat": isinstance(qat_cfg, dict),
        "emit_plan_tokens": eff_emit_plan,
        "use_time_adapter": eff_time_adp,
        "ablate_slots": ablate_slots,
    }

    if eff_quant in ("rtn", "hadamard_rtn", "seft_jacobian", "seft_gn", "awq_rtn", "awq_seft_gn"):
        use_hadamard = eff_quant == "hadamard_rtn"
        use_awq = eff_quant.startswith("awq_")
        base_quant = "rtn" if use_hadamard else (eff_quant[4:] if use_awq else eff_quant)
        calib_batches: list[dict[str, Any]] = []
        if use_awq or base_quant in ("seft_jacobian", "seft_gn"):
            if calib_bank is None:
                raise ValueError(f"{eff_quant} quantization requires --cache-dir with calibration data")
            # Strictly 50/50 ZH/EN op-stratified calibration slice (fixes v1's 12:4 ZH skew!)
            dev_quads = select_balanced_calib_quads(calib_bank.quads.get("dev", []), target_quads=28)
            for start in range(0, len(dev_quads), 4):
                sub_q = dev_quads[start : start + 4]
                ids = [idx for q in sub_q for idx in q["indices"]]
                calib_batches.append(calib_bank.collate(ids, torch.device("cuda")))
            if not calib_batches and use_awq:
                # Fallback to balanced dev natural prompts when only awq_rtn is requested
                dev_ids = (calib_bank.dev_zh_indices[:64] + calib_bank.dev_en_indices[:64]) or calib_bank.dev_indices[:128]
                for start in range(0, len(dev_ids), 16):
                    calib_batches.append(calib_bank.collate(dev_ids[start : start + 16], torch.device("cuda")))

        if use_hadamard:
            had_stats = apply_hadamard_mlp_rotation(
                model,
                block_size=hadamard_block,
                seed=hadamard_seed,
                group_size=eff_group,
                keep_readout_fp16=eff_keep_ro,
                mixed_precision=eff_mixed,
            )
            extra_meta["hadamard_stats"] = {
                k: v for k, v in had_stats.items() if k != "rotated_modules"
            }
            print(
                f"HADAMARD_ROTATE {arm_dir.name} ({eff_mixed}, block={hadamard_block}): "
                f"rotated={had_stats['rotated_layers']} blocks={had_stats['effective_blocks']}",
                flush=True,
            )

        if use_awq:
            mlp_bits = 8 if eff_mixed == "all_int8" else 4
            awq_scales, awq_stats = calibrate_and_apply_awq_mlp_smoothing(
                model,
                calib_batches,
                group_size=eff_group,
                bits=mlp_bits,
                num_loops=extra_meta["num_loops"],
            )
            extra_meta["awq_stats"] = awq_stats
            print(f"AWQ_SMOOTH {arm_dir.name} ({eff_mixed}): {awq_stats}", flush=True)
            if save_awq_scales_path is not None and awq_scales:
                atomic_write(save_awq_scales_path, lambda p: save_file(awq_scales, str(p)))
                extra_meta["awq_scales_path"] = str(save_awq_scales_path)

        sens = None
        if base_quant in ("seft_jacobian", "seft_gn"):
            if base_quant == "seft_gn":
                sens = collect_output_edit_gn_sensitivities(
                    model,
                    calib_batches,
                    dit_readout=dit_readout,
                    num_loops=extra_meta["num_loops"],
                )
            else:
                sens = collect_paired_edit_sensitivities(
                    model,
                    calib_batches,
                    dit_readout=dit_readout,
                    num_loops=extra_meta["num_loops"],
                )
        q_stats = apply_fake_int4_quantization(
            model,
            method=base_quant,
            sensitivities=sens,
            group_size=eff_group,
            quantize_embeddings=eff_q_emb,
            keep_readout_fp16=eff_keep_ro,
            mixed_precision=eff_mixed,
        )
        if save_sensitivities_path is not None and sens is not None:
            sens_fp16 = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in sens.items()}
            atomic_write(save_sensitivities_path, lambda p: save_file(sens_fp16, str(p)))
            extra_meta["sensitivities_path"] = str(save_sensitivities_path)
        extra_meta["quant_stats"] = q_stats
        print(f"QUANTIZED {arm_dir.name} ({eff_quant}, mixed={eff_mixed}): {q_stats}", flush=True)

    tok = load_moss_teacher_tokenizer()
    all_ids = tokenize_moss_prompts(tok, [r["prompt"] for r in rows])

    intervene = (lambda _step, m, _g: torch.zeros_like(m)) if ablate_slots else None

    # Group by EXACT same sequence length to avoid any GDN padding effects at eval time!
    from collections import defaultdict

    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, ids in enumerate(all_ids):
        by_len[len(ids)].append(idx)

    conds: dict[str, Any] = {}
    diag_records: list[dict[str, Any]] = []
    for seq_len in sorted(by_len):
        bucket = by_len[seq_len]
        for start in range(0, len(bucket), batch_size):
            sub_idx = bucket[start : start + batch_size]
            x = torch.tensor([all_ids[i] for i in sub_idx], dtype=torch.long, device="cuda")
            mask = torch.ones_like(x, dtype=torch.bool)
            len_t = torch.full((len(sub_idx),), seq_len, dtype=torch.long, device="cuda")
            roles = build_role_ids(len_t, seq_len)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    x,
                    mask,
                    roles,
                    num_loops=extra_meta["num_loops"] if ecfg.is_looped else None,
                    intervene_slots=intervene,
                    emit_plan_tokens=eff_emit_plan,
                )
            out_lens = out["out_lengths"].tolist()
            if eff_time_adp and out.get("delta_c") is not None:
                c_hi = model.time_adapter.apply_timestep(
                    out["pred_base"], out["delta_c"], 740.0
                ).to(device="cpu", dtype=torch.bfloat16).contiguous()
                c_lo = model.time_adapter.apply_timestep(
                    out["pred_base"], out["delta_c"], 300.0
                ).to(device="cpu", dtype=torch.bfloat16).contiguous()
                for j, orig_i in enumerate(sub_idx):
                    n_j = int(out_lens[j])
                    conds[rows[orig_i]["id"]] = {
                        "high": c_hi[j, :n_j].clone(),
                        "low": c_lo[j, :n_j].clone(),
                    }
            else:
                preds = out["pred"].to(device="cpu", dtype=torch.bfloat16).contiguous()
                for j, orig_i in enumerate(sub_idx):
                    n_j = int(out_lens[j])
                    conds[rows[orig_i]["id"]] = preds[j, :n_j].clone()
            if out["diagnostics"]:
                diag_records.append(out["diagnostics"][-1])

    if diag_records:
        extra_meta["mean_last_rel_delta"] = float(
            np.mean([d["rel_delta"] for d in diag_records if "rel_delta" in d])
        )
        for dkey, mkey in (
            ("salience_mean", "mean_salience"),
            ("sink_mass", "mean_sink_mass"),
            ("active_mass", "mean_active_mass"),
            ("alpha_mean", "mean_alpha"),
            ("alpha_body", "mean_alpha_body"),
            ("alpha_suffix", "mean_alpha_suffix"),
            ("slot_div", "mean_slot_div"),
        ):
            vals = [d[dkey] for d in diag_records if dkey in d]
            if vals:
                extra_meta[mkey] = float(np.mean(vals))

    del model, backbone
    _cleanup_gpu()
    return conds, extra_meta


def _summarize_and_analyze(
    eval_dir: Path,
    rows: list[dict[str, Any]],
    arms: list[str],
    seeds: list[int],
    ratings: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-arm summary tables + SEFT 12-13 Walsh-Fourier spectra + SEFT 19-23 probe menu."""
    row_by_id = {r["id"]: r for r in rows}
    arm_table: dict[str, Any] = {}
    soft_scores_by_arm: dict[str, dict[str, float]] = {a: {} for a in arms}
    strict_scores_by_arm: dict[str, dict[str, float]] = {a: {} for a in arms}
    binding_scores_by_arm: dict[str, dict[str, float]] = {a: {} for a in arms}

    for arm in arms:
        fact_items = [v for v in ratings.values() if v["arm"] == arm and v["kind"] == "factorial"]
        wild_items = [v for v in ratings.values() if v["arm"] == arm and v["kind"] == "wild"]
        hard_wild_items = [v for v in ratings.values() if v["arm"] == arm and v["kind"] == "hard_wild"]

        def avg(items, key):
            return float(np.mean([x[key] for x in items])) if items else 0.0

        zh_fact = [x for x in fact_items if row_by_id[x["id"]]["lang"] == "zh"]
        en_fact = [x for x in fact_items if row_by_id[x["id"]]["lang"] == "en"]
        rows_fact = [x for x in fact_items if row_by_id[x["id"]]["layout_form"] == "rows"]
        named_fact = [x for x in fact_items if row_by_id[x["id"]]["layout_form"] == "named"]
        ocr_fact = [x for x in fact_items if "ocr_s2t_equiv" in x]

        arm_table[arm] = {
            "factorial_n": len(fact_items),
            "factorial_strict": avg(fact_items, "strict"),
            "factorial_binding_strict": avg(fact_items, "binding_strict"),
            "factorial_soft": avg(fact_items, "soft_score"),
            "count_ok": avg(fact_items, "count_ok"),
            "color_ok": avg(fact_items, "color_ok"),
            "placement_ok": avg(fact_items, "placement_ok"),
            "banner_ok": avg(fact_items, "banner_ok"),
            "banner_s2t_equiv": avg(ocr_fact, "ocr_s2t_equiv") if ocr_fact else None,
            "banner_s2t_only": int(sum(1 for x in ocr_fact if x.get("ocr_status") == "s2t_equiv")),
            "banner_corrupt": int(sum(1 for x in ocr_fact if x.get("ocr_status") == "corrupt")),
            "bg_ok": avg(fact_items, "bg_ok"),
            "zh_strict": avg(zh_fact, "strict"),
            "en_strict": avg(en_fact, "strict"),
            "zh_soft": avg(zh_fact, "soft_score"),
            "en_soft": avg(en_fact, "soft_score"),
            "rows_placement": avg(rows_fact, "placement_ok"),
            "named_placement": avg(named_fact, "placement_ok"),
            "wild_n": len(wild_items),
            "wild_strict": avg(wild_items, "strict"),
            "wild_soft": avg(wild_items, "soft_score"),
            "hard_wild_n": len(hard_wild_items),
            "hard_wild_strict": avg(hard_wild_items, "strict"),
            "hard_wild_soft": avg(hard_wild_items, "soft_score"),
            "foil_hits": int(sum(x["foil_hit"] for x in fact_items + wild_items + hard_wild_items)),
        }

        # Average across seeds per row_id for Walsh-Fourier decomposition
        for r in rows:
            if r["kind"] != "factorial":
                continue
            vals = [ratings[f"{r['id']}_{s}_{arm}"] for s in seeds]
            soft_scores_by_arm[arm][r["id"]] = float(np.mean([v["soft_score"] for v in vals]))
            strict_scores_by_arm[arm][r["id"]] = float(np.mean([v["strict"] for v in vals]))
            binding_scores_by_arm[arm][r["id"]] = float(np.mean([v["binding_strict"] for v in vals]))

    ref_arm = "Qwen" if "Qwen" in arms else arms[0]
    seft_soft = analyze_arms_comparison(rows, soft_scores_by_arm, reference_arm=ref_arm)
    seft_strict = analyze_arms_comparison(rows, strict_scores_by_arm, reference_arm=ref_arm)
    seft_binding = analyze_arms_comparison(rows, binding_scores_by_arm, reference_arm=ref_arm)

    # SEFT 19-23 minimax probe menu across all evaluated arms on factorial prompts
    fact_ids = [r["id"] for r in rows if r["kind"] == "factorial"]
    probe_menu = None
    if len(arms) >= 2 and fact_ids:
        mat = np.array([[soft_scores_by_arm[a][rid] for rid in fact_ids] for a in arms])
        probe_menu = select_minimax_probe_menu(mat, budget=min(16, len(fact_ids)), noise_eta=0.03)
        probe_menu["arm_names"] = arms
        probe_menu["selected_row_ids"] = [fact_ids[i] for i in probe_menu["selected_indices"]]

    summary = {
        "runtime": _runtime_info(),
        "arms": arms,
        "seeds": seeds,
        "arm_table": arm_table,
        "seft12_13_soft": seft_soft,
        "seft12_13_strict": seft_strict,
        "seft12_13_binding": seft_binding,
        "seft19_23_probe_menu": probe_menu,
    }
    write_json(eval_dir / "seft_report.json", summary)

    # Print crisp terminal report
    print("\n================ SEFT-COMB EVALUATION SUMMARY ================", flush=True)
    for arm in arms:
        t = arm_table[arm]
        hw_str = f" hwild={t['hard_wild_strict']:.2f}({t['hard_wild_soft']:.2f})" if t["hard_wild_n"] else ""
        s2t_str = f" s2t={t['banner_s2t_only']}/cor={t['banner_corrupt']}" if t["banner_s2t_equiv"] is not None else ""
        print(
            f"{arm:28s} | strict={t['factorial_strict']:.3f} bind={t['factorial_binding_strict']:.3f} "
            f"soft={t['factorial_soft']:.3f} | ZH/EN={t['zh_soft']:.3f}/{t['en_soft']:.3f} "
            f"| plc={t['placement_ok']:.2f} rows/named={t['rows_placement']:.2f}/{t['named_placement']:.2f} "
            f"| wild={t['wild_strict']:.2f}{hw_str}{s2t_str} foil={t['foil_hits']}",
            flush=True,
        )
    print("\n--- SEFT 12-13 Walsh-Fourier Spectrum (Continuous Soft Score, Family 0) ---", flush=True)
    for arm in arms:
        fam0 = seft_soft["arms"][arm].get("0")
        if fam0:
            print(format_spectrum_summary(fam0, title=f"ARM: {arm}"), flush=True)
    for gap_name, fam_map in seft_soft["gaps"].items():
        fam0 = fam_map.get("0")
        if fam0:
            print(format_spectrum_summary(fam0, title=f"GAP: {gap_name}"), flush=True)
    print("==============================================================\n", flush=True)
    return summary


def _build_render_settings(args) -> dict[str, Any]:
    """Build MOSS DiT rendering settings from CLI flags (stock, TaylorSeer+DynCFG, or 8-step DMD)."""
    s = dict(DEFAULT_SETTINGS)
    dmd_repo = str(getattr(args, "dmd_repo", "") or "").strip()
    steps_arg = int(getattr(args, "steps", 0) or 0)
    cfg_arg = float(getattr(args, "cfg", -1.0))
    if dmd_repo:
        s["dmd_repo"] = dmd_repo
        s["dmd_lora_strength"] = float(getattr(args, "dmd_lora_strength", 1.0))
        s["steps"] = steps_arg if steps_arg > 0 else 8
        s["cfg"] = cfg_arg if cfg_arg >= 0.0 else 1.0
        s["skip_negative"] = []
    else:
        s["steps"] = steps_arg if steps_arg > 0 else int(DEFAULT_SETTINGS["steps"])
        s["cfg"] = cfg_arg if cfg_arg >= 0.0 else float(DEFAULT_SETTINGS["cfg"])
        s["cfg_truncation"] = float(getattr(args, "cfg_truncation", 1.0))
        s["cfg_dyn_thresh"] = float(getattr(args, "cfg_dyn_thresh", 0.0))
        s["cfg_dyn_min_frac"] = float(getattr(args, "cfg_dyn_min_frac", 0.45))
        s["step_cache"] = str(getattr(args, "step_cache", "off"))
        s["step_cache_threshold"] = float(getattr(args, "step_cache_threshold", 0.0))
        s["taylor_order"] = int(getattr(args, "taylor_order", 2))
        raw_skip = int(getattr(args, "taylor_max_skip", 0) or 0)
        s["taylor_max_skip"] = raw_skip if raw_skip > 0 else (2 if s["steps"] <= 25 else 3)
        s["taylor_warmup"] = int(getattr(args, "taylor_warmup", 3))
    # DiT Priorities 1-4 (apply cleanly to BOTH 20-step Stock and 8-step DataSpace DMD!)
    s["dit_fp8"] = bool(getattr(args, "dit_fp8", False))
    s["dit_sage_attn"] = bool(getattr(args, "dit_sage_attn", False))
    s["dit_mixed_quant"] = str(getattr(args, "dit_mixed_quant", "none") or "none")
    s["dit_sparse_window"] = int(getattr(args, "dit_sparse_window", 0) or 0)
    s["dit_sparse_stride"] = int(getattr(args, "dit_sparse_stride", 4) or 0)
    s["dit_sparse_from_frac"] = float(getattr(args, "dit_sparse_from_frac", 0.40))
    s["dit_lite_dir"] = str(getattr(args, "dit_lite", "") or "").strip()
    return s


def _add_render_accel_args(sp: argparse.ArgumentParser, *, with_speed_bench: bool = False) -> None:
    sp.add_argument("--steps", type=int, default=0, help="Sampling steps (0 -> 20 stock, 8 with --dmd-repo)")
    sp.add_argument("--cfg", type=float, default=-1.0, help="CFG scale (<0 -> 3.0 stock, 1.0 with --dmd-repo)")
    sp.add_argument(
        "--dmd-repo",
        default="",
        help="8-step DataSpace DMD repo/dir or alias ('base8' -> lodestones/MOSS-Image-Base-8-steps-dmd, 'sft8' -> SFT)",
    )
    sp.add_argument("--dmd-lora-strength", type=float, default=1.0, help="Strength for 8-step DMD lora.safetensors")
    sp.add_argument(
        "--cfg-truncation",
        type=float,
        default=1.0,
        help="Static CFG truncation fraction in [0,1] (1.0=off; e.g. 0.60 drops negative branch on last 40%% steps)",
    )
    sp.add_argument(
        "--cfg-dyn-thresh",
        type=float,
        default=0.0,
        help="Dynamic CFG convergence threshold on ||v_pos-v_neg||/||v_pos|| (0=off; e.g. 0.18)",
    )
    sp.add_argument(
        "--cfg-dyn-min-frac",
        type=float,
        default=0.45,
        help="Minimum step fraction before dynamic CFG cutoff may trigger (protects early layout/counting/OCR)",
    )
    sp.add_argument(
        "--step-cache",
        choices=["off", "fbcache", "taylorseer"],
        default="off",
        help="Zero-training DiT step cache: off, fbcache (0th-order), or taylorseer (2nd-order extrapolation)",
    )
    sp.add_argument(
        "--step-cache-threshold",
        type=float,
        default=0.0,
        help="Block-0 relative L1 gate (0 -> auto step-scaled from 50-step base 0.025 fbcache / 0.045 taylorseer, e.g. 0.1125 at 20 steps)",
    )
    sp.add_argument("--taylor-order", type=int, choices=[1, 2], default=2, help="TaylorSeer extrapolation order (1 or 2)")
    sp.add_argument("--taylor-max-skip", type=int, default=0, help="Max consecutive cached steps (0 -> auto: 2 for <=25 steps, 3 otherwise)")
    sp.add_argument("--taylor-warmup", type=int, default=0, help="Initial full DiT steps before TaylorSeer may skip (0 -> auto: 5 for <=25 steps, 3 otherwise)")
    # DiT Priorities 1-4 (stack cleanly on BOTH 20-step Stock AND 8-step DataSpace DMD!)
    sp.add_argument("--dit-fp8", action="store_true", help="DiT P1: Blackwell/Ada FP8 W8A8 dynamic GEMMs (torch._scaled_mm)")
    sp.add_argument("--dit-sage-attn", action="store_true", help="DiT P1: SageAttention2 INT8 QK^T attention w/ K-mean smoothing")
    sp.add_argument(
        "--dit-mixed-quant",
        choices=["none", "boundary_attn_int8", "boundary_attn_fp8"],
        default="none",
        help="DiT P2: Sensitivity-guided mixed precision (L0-2/39-41 + Attn INT8/FP8, mid-36 FFNs Hadamard INT4)",
    )
    sp.add_argument("--dit-sparse-window", type=int, default=0, help="DiT P3: Late-step 2D local window radius in latent tokens (0=off; e.g. 12 at 1024px)")
    sp.add_argument("--dit-sparse-stride", type=int, default=4, help="DiT P3: Global spatial anchor stride inside sparse late-step attention")
    sp.add_argument("--dit-sparse-from-frac", type=float, default=0.40, help="DiT P3: Step fraction from which sparse local+global-text attention engages")
    sp.add_argument("--dit-lite", default="", help="DiT P4: Path to pruned MOSS-DiT-Lite directory (prune_manifest.json + dit_lite.safetensors)")
    if with_speed_bench:
        sp.add_argument(
            "--speed-bench",
            action="store_true",
            help="Automatically A/B benchmark each evaluated arm across [Stock 20-step, TaylorSeer+DynCFG, 8-step DMD] in one pass",
        )
        sp.add_argument(
            "--speed-bench-dmd",
            default=DEFAULT_DMD_REPO,
            help="DMD bundle repo/alias used for the __dmd8 arm in --speed-bench",
        )
        sp.add_argument(
            "--quantize-only",
            action="store_true",
            help="For arms in --quantize-arms, skip rendering the unquantized BF16 twin (faster A/B evals)",
        )


def _archive_results(src_dir: Path, zip_name: str, drive_dir: Path | None) -> Path:
    """Create downloadable zip in /content/ (excluding raw PNGs by default or keeping lightweight report + sample grid)."""
    out_zip = Path("/content") / zip_name if Path("/content").is_dir() else src_dir.parent / zip_name

    def write(tmp: Path):
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for f in sorted(src_dir.rglob("*")):
                if f.is_file() and f.suffix in (".json", ".txt", ".md"):
                    z.write(f, f.relative_to(src_dir))

    atomic_write(out_zip, write)
    if drive_dir is not None and drive_dir.parent.is_dir():
        drive_dir.mkdir(parents=True, exist_ok=True)
        dst = drive_dir / zip_name
        atomic_write(dst, lambda p: p.write_bytes(out_zip.read_bytes()))
        print(f"ARCHIVED_TO_DRIVE: {dst} ({sha256_file(dst)[:12]})", flush=True)
    print(f"RESULT_ZIP: {out_zip} ({sha256_file(out_zip)[:12]})", flush=True)
    return out_zip


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def cmd_phase1_baseline(args) -> None:
    """Phase 1: Fast 4x-7x batched Qwen-9B SEFT 12-13 baseline + parity/speed verification."""
    rows = _build_eval_rows(
        args.families,
        include_wild=not args.no_wild,
        include_hard_wild=args.hard_wild,
        full_256=args.full_256,
    )
    eff_dit, eff_vae, eff_judge = _resolve_eval_batches(args.dit_batch, args.vae_batch, args.judge_batch)
    work_dir = Path(args.work_dir) / "phase1_baseline"
    work_dir.mkdir(parents=True, exist_ok=True)
    write_json(work_dir / "rows.json", rows)

    print(
        f"PHASE1_START: {len(rows)} prompts, seeds={args.seeds}, "
        f"dit_batch={eff_dit}, vae_batch={eff_vae}, judge_batch={eff_judge}",
        flush=True,
    )
    qwen_conds, neg_cond = _encode_teacher_for_rows(rows, work_dir / "cond_cache")
    conditions = {r["id"]: {"Qwen": qwen_conds[r["id"]]} for r in rows}

    render_settings = _build_render_settings(args)
    render_stats = render_jobs_batched(
        work_dir,
        rows,
        ["Qwen"],
        args.seeds,
        conditions,
        neg_cond,
        dit_batch=eff_dit,
        vae_batch=eff_vae,
        settings=render_settings,
        run_id="phase1-qwen",
        verify_parity=True,
        compile_dit=args.compile,
    )
    write_json(work_dir / "render_stats.json", render_stats)
    print("RENDER_STATS:", render_stats, flush=True)

    ratings, _ = evaluate_render_dir(
        work_dir, rows, ["Qwen"], args.seeds, judge_batch=eff_judge
    )
    _summarize_and_analyze(work_dir, rows, ["Qwen"], args.seeds, ratings)
    _archive_results(work_dir, "seft-comb-phase1-baseline.zip", Path(args.drive_root) / "seft-comb")


def cmd_prepare_cache(args) -> None:
    """Build exact same-length Qwen3.5-9B teacher feature cache for training."""
    reuse_dir = Path(args.reuse_cache) if getattr(args, "reuse_cache", "") else None
    build_or_load_teacher_cache(
        Path(args.cache_dir),
        Path(args.drive_root),
        max_nat_train=args.max_nat_train,
        max_nat_dev=args.max_nat_dev,
        num_train_quads=args.train_quads,
        num_dev_quads=args.dev_quads,
        num_hard_train=getattr(args, "hard_train", 0),
        num_hard_dev=getattr(args, "hard_dev", 0),
        num_concept_train=getattr(args, "concept_train", 0),
        num_concept_dev=getattr(args, "concept_dev", 0),
        num_open_train=getattr(args, "open_train", 0),
        num_open_dev=getattr(args, "open_dev", 0),
        num_char_train=getattr(args, "char_train", 0),
        num_char_dev=getattr(args, "char_dev", 0),
        char_top_k=getattr(args, "char_top_k", 5000),
        num_dense_train=getattr(args, "dense_train", 0),
        num_dense_dev=getattr(args, "dense_dev", 0),
        num_ocr_train=getattr(args, "ocr_train", 0),
        num_ocr_dev=getattr(args, "ocr_dev", 0),
        reuse_cache_dir=reuse_dir,
        extract_batch=args.extract_batch,
    )


def _load_or_build_readout_with_fisher(
    cache_dir: Path,
    work_dir: Path,
    drive_root: Path,
    bank: TeacherFeatureBank,
    *,
    probe_layers: tuple[int, ...],
    sample_probes: int,
    use_fisher: bool,
    fisher_samples: int = 32,
    skip_negative: tuple[int, ...] = (),
    keep_dit_for_traj: bool = False,
) -> MultiDepthDiTReadout:
    """Build MultiDepthDiTReadout and optionally load/calibrate DiT CFG-Fisher (with optional SLG)
    and/or keep frozen DiT layers for v7 pure-text self-evolution trajectory in a SINGLE DiT load!
    """
    if not use_fisher:
        return build_multidepth_readout(
            "cuda",
            probe_layers=probe_layers,
            sample_probes_per_step=sample_probes,
            keep_dit_for_traj=keep_dit_for_traj,
        )

    slg_tag = ("_slg" + "_".join(str(i) for i in sorted(skip_negative))) if skip_negative else ""
    fisher_fname = f"dit_probe_fisher{slg_tag}.safetensors"
    local_f = cache_dir / fisher_fname
    drive_f = drive_root / "seft-comb" / fisher_fname
    for cand in (local_f, drive_f):
        if cand.is_file():
            fw = load_file(str(cand), device="cpu")
            if all(k in fw for k in ("layer_w", "k_w", "v_w")):
                print(f"DIT_FISHER_CACHE_HIT: {cand}", flush=True)
                return build_multidepth_readout(
                    "cuda",
                    probe_layers=probe_layers,
                    sample_probes_per_step=sample_probes,
                    fisher_weights=fw,
                    keep_dit_for_traj=keep_dit_for_traj,
                )

    # Extract/load empty-prompt negative BEFORE loading DiT to keep peak VRAM low
    neg_4096 = _load_or_extract_negative_state(cache_dir, work_dir, drive_root)
    api = load_pinned_pipeline_module()
    dit = load_moss_component(api, "transformer", device="cuda").eval().requires_grad_(False)
    resolved_layers = tuple(range(len(dit.layers))) if probe_layers == (-1,) else probe_layers
    readout = MultiDepthDiTReadout(
        dit,
        probe_layers=resolved_layers,
        sample_probes_per_step=sample_probes,
        keep_dit_for_traj=keep_dit_for_traj,
    ).to("cuda")
    _, _, _, vram_gb = _gpu_capabilities()
    f_batch = 4 if vram_gb >= 40.0 else 2
    fw = calibrate_dit_probe_fisher(
        dit,
        readout,
        bank,
        neg_4096=neg_4096,
        skip_negative=skip_negative,
        device="cuda",
        num_samples=fisher_samples,
        batch_size=f_batch,
        resolution=256,
    )
    readout.set_fisher_weights(fw["layer_w"], fw["k_w"], fw["v_w"])
    if not keep_dit_for_traj:
        del dit
        _cleanup_gpu()

    atomic_write(local_f, lambda p: save_file(fw, str(p)))
    if drive_f.parent.parent.is_dir():
        drive_f.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(drive_f, lambda p: save_file(fw, str(p)))
        print(f"DIT_FISHER_SAVED: {drive_f}", flush=True)
    return readout


def cmd_train(args) -> None:
    """Train one or more ablation arms (`arm0_full24` .. `v7_moss_dit_bidir4`)."""
    cache_dir = Path(args.cache_dir)
    if not (cache_dir / "cache_meta.json").is_file():
        cmd_prepare_cache(args)

    _, _, _, vram_gb = _gpu_capabilities()
    has_v7 = any(a.startswith("v7_") for a in args.arms)
    has_v6 = any(a.startswith(("v6_", "v7_", "v8_")) for a in args.arms)
    has_v4 = any(a.startswith(("v4_", "v6_", "v7_", "v8_")) for a in args.arms)
    has_v3 = any(a.startswith("v3_") for a in args.arms)
    if args.dit_probes == 42 or (args.dit_probes == 0 and has_v4):
        probe_layers: tuple[int, ...] = (-1,)
        sample_probes = args.sample_probes if args.sample_probes > 0 else 5
    elif args.dit_probes == 5 or (args.dit_probes == 0 and has_v3):
        probe_layers = (0, 10, 21, 31, 41)
        sample_probes = args.sample_probes
    else:
        probe_layers = (0, 14, 28)
        sample_probes = args.sample_probes
    use_dit_fisher = bool(args.dit_fisher or (has_v6 and not args.no_dit_fisher))
    use_dit_svd_raw = bool(args.dit_svd_raw or (has_v7 and not args.no_dit_svd_raw))
    use_asym_kv = bool(args.asym_kv or (has_v7 and not args.no_asym_kv))
    # v7.1: 42L pure-text trajectory without image tokens is OOD (caused gn=34..139 spikes);
    # keep strictly opt-in via --dit-text-traj (default OFF for all arms including v7_*!).
    use_dit_text_traj = bool(args.dit_text_traj and not args.no_dit_text_traj)
    skip_neg = tuple(args.slg_skip) if args.slg_skip is not None else ((22,) if has_v7 else ())

    cache_dev = _resolve_cache_device(
        args.cache_device, cache_dir, max_gpu_gib=(22.0 if use_dit_text_traj else 32.0)
    )
    print(
        f"TEACHER_BANK_DEVICE: {cache_dev} | v7_opts=(svd_raw={use_dit_svd_raw}, "
        f"text_traj={use_dit_text_traj}, asym_kv={use_asym_kv}, slg={list(skip_neg)})",
        flush=True,
    )
    bank = TeacherFeatureBank(cache_dir, device=cache_dev)

    dit_readout = (
        None
        if args.no_dit_readout
        else _load_or_build_readout_with_fisher(
            cache_dir,
            Path(args.work_dir),
            Path(args.drive_root),
            bank,
            probe_layers=probe_layers,
            sample_probes=sample_probes,
            use_fisher=use_dit_fisher,
            fisher_samples=args.fisher_samples,
            skip_negative=skip_neg,
            keep_dit_for_traj=use_dit_text_traj,
        )
    )
    resolved_probes = dit_readout.probe_layers if dit_readout is not None else probe_layers
    out_dir = Path(args.work_dir) / "trained_arms"
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_ckpt = Path(args.drive_root) / "seft-comb" / "trained_arms"

    summaries = {}
    for arm in args.arms:
        arm_tag = f"{args.arm_prefix}{arm}"
        is_v4_arm = arm.startswith(("v4_", "v6_", "v7_", "v8_"))
        is_v3_arm = arm.startswith("v3_")
        body_raw_end = (
            args.body_raw_end
            if args.body_raw_end >= 0.0
            else (0.25 if is_v4_arm else (0.02 if is_v3_arm else 1.0))
        )
        eff_lora_rank = args.lora_rank if args.lora_rank > 0 else (64 if arm.startswith("v8_") else 32)
        tcfg = TrainConfig(
            arm=arm,
            backbone=args.backbone,
            steps=args.steps,
            batch_size=args.batch_size,
            quad_batch=args.quad_batch,
            quad_every=args.quad_every,
            head_lr=args.head_lr,
            backbone_lr=args.backbone_lr,
            seed=args.seed,
            backbone_mode=args.backbone_mode,
            lora_rank=eff_lora_rank,
            lora_alpha=args.lora_alpha if args.lora_alpha > 0 else float(2 * eff_lora_rank),
            unfreeze_from_layer=args.unfreeze_from,
            neuro_evict_frac=float(getattr(args, "neuro_evict_frac", -1.0)),
            eval_every=args.eval_every,
            compile_head=args.compile,
            grad_checkpoint=args.grad_checkpoint,
            enable_seft_loss=args.seft_loss,
            w_seft_pair=args.w_seft_pair,
            w_seft_contrast=args.w_seft_contrast,
            w_seft_null=args.w_seft_null,
            body_raw_end_weight=body_raw_end,
            dit_probe_layers=resolved_probes,
            sample_probes_per_step=sample_probes,
            dit_fisher=use_dit_fisher,
            dit_svd_raw=use_dit_svd_raw,
            dit_text_traj=use_dit_text_traj,
            w_text_traj=args.w_text_traj,
            text_traj_every=args.text_traj_every,
            asym_kv_loss=use_asym_kv,
            pyramid_taps=tuple(args.pyramid_taps) if args.pyramid_taps else None,
            length_bucketed=not args.no_length_bucket,
            balance_lang=bool(args.balance_lang and not args.no_balance_lang),
            qat_steps=args.qat_steps,
            qat_lr_scale=args.qat_lr_scale,
            qat_mode=args.qat_mode,
            qat_mixed_precision=args.qat_mixed,
            qat_eval_every=args.qat_eval_every,
            qat_warm_seft_gn=not args.no_qat_warm_seft_gn,
            qat_tag_suffix=args.qat_tag_suffix,
        )
        summaries[arm_tag] = train_arm(
            bank, out_dir, tcfg, dit_readout=dit_readout, device="cuda", arm_tag=arm_tag
        )
        # Mirror compact delta checkpoint + summary (and optional QAT sibling) to Drive immediately!
        if drive_ckpt.parent.parent.is_dir():
            tags_to_sync = [arm_tag]
            qat_sibling = f"{arm_tag}{args.qat_tag_suffix}"
            if args.qat_steps > 0 and (out_dir / qat_sibling).is_dir():
                tags_to_sync.append(qat_sibling)
            for sync_tag in tags_to_sync:
                dst_arm = drive_ckpt / sync_tag
                dst_arm.mkdir(parents=True, exist_ok=True)
                for fname in ("best_delta.safetensors", "config.json", "summary.json", "history.json", "neuro_ct_scan.json"):
                    src_f = out_dir / sync_tag / fname
                    if src_f.is_file():
                        atomic_write(dst_arm / fname, lambda p, _s=src_f: p.write_bytes(_s.read_bytes()))
                print(f"BACKUP_TO_DRIVE: {dst_arm}", flush=True)
        _cleanup_gpu()

    write_json(out_dir / "all_train_summaries.json", summaries)
    _archive_results(out_dir, "seft-comb-train-logs.zip", Path(args.drive_root) / "seft-comb")


def cmd_qat(args) -> None:
    """Run standalone STE QAT (e.g. `lora_ste` at `gdn_attn_head_int8` or `attn_head_int8`) on
    ANY already-trained checkpoint without re-running Stage 1!
    """
    cache_dir = Path(args.cache_dir)
    if not (cache_dir / "cache_meta.json").is_file():
        raise FileNotFoundError(f"QAT requires teacher cache at {cache_dir}")

    raw_dirs = args.trained_dir if isinstance(args.trained_dir, list) else [args.trained_dir]
    trained_dirs = [Path(d) for d in raw_dirs]
    arm_dir = _resolve_arm_dir(args.arm, trained_dirs, Path(args.drive_root))

    cfg_raw = json.loads((arm_dir / "config.json").read_text(encoding="utf-8"))
    ecfg = _load_encoder_config_from_doc(cfg_raw)
    tr_raw = dict(cfg_raw.get("train", {}))

    cache_dev = _resolve_cache_device(args.cache_device, cache_dir, max_gpu_gib=32.0)
    print(f"TEACHER_BANK_DEVICE: {cache_dev}", flush=True)
    bank = TeacherFeatureBank(cache_dir, device=cache_dev)

    if args.dit_probes == 42 or (args.dit_probes == 0 and ecfg.arm.startswith(("v4_", "v6_", "v7_"))):
        probe_layers: tuple[int, ...] = (-1,)
        sample_probes = args.sample_probes if args.sample_probes > 0 else 5
    elif args.dit_probes == 5 or (args.dit_probes == 0 and ecfg.arm.startswith("v3_")):
        probe_layers = (0, 10, 21, 31, 41)
        sample_probes = args.sample_probes
    else:
        probe_layers = (0, 14, 28)
        sample_probes = args.sample_probes

    dit_readout = (
        None
        if args.no_dit_readout
        else build_multidepth_readout(
            "cuda", probe_layers=probe_layers, sample_probes_per_step=sample_probes
        )
    )
    resolved_probes = dit_readout.probe_layers if dit_readout is not None else probe_layers

    backbone = load_qwen_text_backbone(
        backbone=ecfg.backbone, keep_layers=ecfg.keep_layers, device="cuda"
    )
    model = MossCombEncoder(ecfg, backbone).to("cuda")
    model.load_trainable_state_dict(load_file(str(arm_dir / "best_delta.safetensors"), device="cuda"))

    body_raw_end = (
        args.body_raw_end
        if args.body_raw_end >= 0.0
        else float(tr_raw.get("body_raw_end_weight", 0.25 if ecfg.arm.startswith(("v4_", "v6_", "v7_", "v8_")) else 1.0))
    )
    tcfg = TrainConfig(
        arm=ecfg.arm,
        backbone=ecfg.backbone,
        steps=int(tr_raw.get("steps", 8000)),
        batch_size=args.batch_size,
        quad_batch=args.quad_batch,
        quad_every=args.quad_every,
        head_lr=args.head_lr if args.head_lr > 0 else float(tr_raw.get("head_lr", 3e-4)),
        backbone_lr=args.backbone_lr if args.backbone_lr > 0 else float(tr_raw.get("backbone_lr", 8e-5)),
        seed=args.seed,
        backbone_mode=ecfg.backbone_mode,
        lora_rank=ecfg.lora_rank,
        lora_alpha=ecfg.lora_alpha,
        unfreeze_from_layer=ecfg.unfreeze_from_layer,
        enable_seft_loss=bool(tr_raw.get("enable_seft_loss", True)),
        w_seft_pair=float(tr_raw.get("w_seft_pair", 0.35)),
        w_seft_contrast=float(tr_raw.get("w_seft_contrast", 0.10)),
        w_seft_null=float(tr_raw.get("w_seft_null", 0.20)),
        body_raw_end_weight=body_raw_end,
        dit_probe_layers=resolved_probes,
        sample_probes_per_step=sample_probes,
        length_bucketed=not args.no_length_bucket,
        balance_lang=bool(args.balance_lang and not args.no_balance_lang),
        qat_steps=args.qat_steps,
        qat_lr_scale=args.qat_lr_scale,
        qat_mode=args.qat_mode,
        qat_mixed_precision=args.qat_mixed,
        qat_eval_every=args.qat_eval_every,
        qat_warm_seft_gn=not args.no_qat_warm_seft_gn,
        qat_tag_suffix=args.qat_tag_suffix,
    )

    out_dir = Path(args.work_dir) / "trained_arms"
    out_dir.mkdir(parents=True, exist_ok=True)
    qat_summary = run_ste_qat_phase(
        model,
        bank,
        out_dir,
        tcfg,
        dit_readout=dit_readout,
        device="cuda",
        arm_tag=args.arm,
        qat_tag_suffix=args.qat_tag_suffix,
        qat_mode=args.qat_mode,
    )
    drive_ckpt = Path(args.drive_root) / "seft-comb" / "trained_arms"
    qat_tag = f"{args.arm}{args.qat_tag_suffix}"
    if drive_ckpt.parent.parent.is_dir() and (out_dir / qat_tag).is_dir():
        dst_arm = drive_ckpt / qat_tag
        dst_arm.mkdir(parents=True, exist_ok=True)
        for fname in ("best_delta.safetensors", "config.json", "summary.json", "history.json"):
            src_f = out_dir / qat_tag / fname
            if src_f.is_file():
                atomic_write(dst_arm / fname, lambda p, _s=src_f: p.write_bytes(_s.read_bytes()))
        print(f"BACKUP_TO_DRIVE: {dst_arm}", flush=True)
    _cleanup_gpu()
    _archive_results(out_dir, "seft-comb-train-logs.zip", Path(args.drive_root) / "seft-comb")
    print("STANDALONE_QAT_SUMMARY:", qat_summary, flush=True)


@torch.no_grad()
def _load_or_extract_negative_state(
    cache_dir: Path, work_dir: Path, drive_root: Path
) -> torch.Tensor:
    """Obtain exact Qwen3.5-9B teacher state for empty prompt `""` (cached across runs)."""
    local_neg = cache_dir / "negative_state.safetensors"
    drive_neg = drive_root / "seft-comb" / "negative_state.safetensors"
    for cand in (local_neg, drive_neg):
        if cand.is_file():
            sd = load_file(str(cand), device="cpu")
            if "__negative__" in sd:
                print(f"NEG_STATE_CACHE_HIT: {cand}", flush=True)
                return sd["__negative__"]

    # Reuse from any existing eval teacher cache in work_dir (instant 0.01s, no 9B load!)
    if work_dir.is_dir():
        for cand in sorted(work_dir.glob("*/cond_cache/teacher_eval_*.safetensors")):
            try:
                sd = load_file(str(cand), device="cpu")
                if "__negative__" in sd:
                    neg = sd["__negative__"]
                    atomic_write(local_neg, lambda p: save_file({"__negative__": neg}, str(p)))
                    print(f"NEG_STATE_REUSED_FROM_EVAL: {cand}", flush=True)
                    return neg
            except Exception:
                continue

    # Extract once from pinned Qwen3.5-9B teacher (~12s), then immediately free VRAM!
    print("NEG_STATE_EXTRACTING: encoding empty prompt '' with Qwen3.5-9B teacher...", flush=True)
    tok = load_moss_teacher_tokenizer()
    all_ids = tokenize_moss_prompts(tok, [""])
    teacher = load_moss_teacher_encoder("cuda")
    neg = extract_teacher_states_same_length(teacher, all_ids, batch_size=1, verify_parity=False)[0]
    del teacher
    _cleanup_gpu()
    atomic_write(local_neg, lambda p: save_file({"__negative__": neg}, str(p)))
    if drive_neg.parent.parent.is_dir():
        drive_neg.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(drive_neg, lambda p: save_file({"__negative__": neg}, str(p)))
        print(f"NEG_STATE_SAVED: {drive_neg}", flush=True)
    return neg


def cmd_distill_vel(args) -> None:
    """Run Frozen-DiT 1-step CFG-Delta flow-matching velocity distillation on an existing Stage-1 checkpoint.

    Loads the pinned 42-layer MOSS-Image-Base DiT ONCE (shared with MultiDepthDiTReadout -> zero
    duplicate DiT VRAM) and backprops the exact CFG text-guidance Jacobian `Δv = v(c) - v(∅)` into
    LoRA + 4L Head + Readout while keeping 100% of pretrained backbone weights frozen (zero rare-CJK drift!).
    """
    cache_dir = Path(args.cache_dir)
    if not (cache_dir / "cache_meta.json").is_file():
        raise FileNotFoundError(f"distill-vel requires teacher cache at {cache_dir}")

    raw_dirs = args.trained_dir if isinstance(args.trained_dir, list) else [args.trained_dir]
    trained_dirs = [Path(d) for d in raw_dirs]
    arm_dir = _resolve_arm_dir(args.arm, trained_dirs, Path(args.drive_root))

    cfg_raw = json.loads((arm_dir / "config.json").read_text(encoding="utf-8"))
    ecfg = _load_encoder_config_from_doc(cfg_raw)
    tr_raw = dict(cfg_raw.get("train", {}))

    # Extract/load exact empty-prompt teacher state BEFORE loading DiT + Bank so peak VRAM stays minimal!
    neg_4096 = _load_or_extract_negative_state(cache_dir, Path(args.work_dir), Path(args.drive_root))

    cache_dev = _resolve_cache_device(args.cache_device, cache_dir, max_gpu_gib=22.0)
    print(f"TEACHER_BANK_DEVICE: {cache_dev}", flush=True)
    bank = TeacherFeatureBank(cache_dir, device=cache_dev)

    # Load frozen MOSS DiT ONCE and share its text_embedder/probes with MultiDepthDiTReadout!
    api = load_pinned_pipeline_module()
    dit = load_moss_component(api, "transformer", device="cuda").eval().requires_grad_(False)
    dit_readout = MultiDepthDiTReadout(dit, probe_layers=(0, 10, 21, 31, 41)).to("cuda").eval()

    # Optional Quantized-DiT Pre-Compensation (`--student-dit-quant boundary_attn_fp8|boundary_attn_int8`):
    # Keep gold teacher `dit` in unquantized BF16 while student encoder gradients pass through the
    # deployed quantized P2 DiT (`v_stu(P2) -> v_tea(BF16)`), teaching the 2B encoder to pre-cancel
    # P2's systematic quantization error at zero extra inference cost!
    student_dit = None
    sdit_quant = str(getattr(args, "student_dit_quant", "none") or "none")
    if sdit_quant != "none":
        import copy as _copy
        from .dit_v8 import apply_dit_mixed_precision

        student_dit = _copy.deepcopy(dit).eval().requires_grad_(False)
        sq_stats = apply_dit_mixed_precision(student_dit, profile=sdit_quant)
        print(f"STUDENT_DIT_QUANT_APPLIED ({sdit_quant}): {sq_stats}", flush=True)

    backbone = load_qwen_text_backbone(
        backbone=ecfg.backbone, keep_layers=ecfg.keep_layers, device="cuda"
    )
    model = MossCombEncoder(ecfg, backbone).to("cuda")
    model.load_trainable_state_dict(load_file(str(arm_dir / "best_delta.safetensors"), device="cuda"))

    body_raw_end = (
        args.body_raw_end
        if args.body_raw_end >= 0.0
        else float(tr_raw.get("body_raw_end_weight", 0.25 if ecfg.arm.startswith(("v4_", "v6_", "v7_", "v8_")) else 1.0))
    )
    tcfg = TrainConfig(
        arm=ecfg.arm,
        backbone=ecfg.backbone,
        steps=int(tr_raw.get("steps", 8000)),
        batch_size=args.vel_batch_size,
        quad_batch=max(1, args.vel_batch_size // 4),
        quad_every=args.quad_every,
        head_lr=args.head_lr if args.head_lr > 0 else float(tr_raw.get("head_lr", 3e-4)),
        backbone_lr=args.backbone_lr if args.backbone_lr > 0 else float(tr_raw.get("backbone_lr", 8e-5)),
        seed=args.seed,
        backbone_mode=ecfg.backbone_mode,
        lora_rank=ecfg.lora_rank,
        lora_alpha=ecfg.lora_alpha,
        unfreeze_from_layer=ecfg.unfreeze_from_layer,
        body_raw_end_weight=body_raw_end,
        dit_probe_layers=dit_readout.probe_layers,
        dit_svd_raw=bool(tr_raw.get("dit_svd_raw", ecfg.is_v7)),
        length_bucketed=True,
        balance_lang=False,
    )

    out_dir = Path(args.work_dir) / "trained_arms"
    out_dir.mkdir(parents=True, exist_ok=True)
    vel_summary = run_dit_velocity_distillation(
        model,
        dit,
        bank,
        out_dir,
        tcfg,
        dit_readout=dit_readout,
        neg_4096=neg_4096,
        device="cuda",
        arm_tag=args.arm,
        vel_steps=args.vel_steps,
        vel_batch_size=args.vel_batch_size,
        vel_grad_accum=args.vel_grad_accum,
        vel_resolution=args.vel_resolution,
        vel_lr_scale=args.vel_lr_scale,
        w_vel=args.w_vel,
        w_anchor_raw=args.w_anchor_raw,
        w_anchor_ref=args.w_anchor_ref,
        vel_grad_clip=args.vel_grad_clip,
        vel_eval_every=args.vel_eval_every,
        vel_tag_suffix=args.vel_tag_suffix,
    )

    drive_ckpt = Path(args.drive_root) / "seft-comb" / "trained_arms"
    vel_tag = f"{args.arm}{args.vel_tag_suffix}"
    if drive_ckpt.parent.parent.is_dir() and (out_dir / vel_tag).is_dir():
        dst_arm = drive_ckpt / vel_tag
        dst_arm.mkdir(parents=True, exist_ok=True)
        for fname in ("best_delta.safetensors", "config.json", "summary.json", "history.json"):
            src_f = out_dir / vel_tag / fname
            if src_f.is_file():
                atomic_write(dst_arm / fname, lambda p, _s=src_f: p.write_bytes(_s.read_bytes()))
        print(f"BACKUP_TO_DRIVE: {dst_arm}", flush=True)

    del dit, dit_readout, model, backbone, bank
    _cleanup_gpu()
    _archive_results(out_dir, "seft-comb-train-logs.zip", Path(args.drive_root) / "seft-comb")
    print("VEL_DISTILL_SUMMARY:", vel_summary, flush=True)


def cmd_distill_canon(args) -> None:
    """v6 Innovation 5 (and 8-step DMD Stage-2 alignment): Canonical-Prompt Latent Velocity + Suffix Super-Distillation.

    Creates a clean comparison variant `<arm><canon_tag_suffix>` (default `_canon`, or auto `_dmd8` /
    `_canon_dmd8` when `--dmd-repo` is set) aligned from tricky `p_hard` prompts directly to Qwen3.5-9B's
    canonical `p_canon` velocity field and 7-token chat suffix, anchored with natural batches (plus direct
    natural-prompt DMD velocity matching when `--dmd-repo` is active!).
    """
    cache_dir = Path(args.cache_dir)
    if not (cache_dir / "cache_meta.json").is_file():
        # Check common prebuilt local caches before auto-building a compact anchor cache
        found_alt = None
        for cand in (
            Path("/content/seft-comb-cache-v65"),
            Path("/content/seft-comb-cache-v6"),
            Path("/content/seft-comb-cache-v5"),
        ):
            if (cand / "cache_meta.json").is_file():
                found_alt = cand
                break
        if found_alt is not None:
            print(f"AUTO_CACHE_FOUND: reusing natural teacher cache at {found_alt}", flush=True)
            cache_dir = found_alt
        elif int(getattr(args, "auto_anchor_size", 0)) > 0:
            n_anc = int(args.auto_anchor_size)
            print(
                f"AUTO_BUILD_ANCHOR_CACHE: {cache_dir} missing -> building fast compact bilingual "
                f"anchor cache ({n_anc} nat + 200 quads + 200 hard + 200 concepts)...",
                flush=True,
            )
            build_or_load_teacher_cache(
                cache_dir,
                Path(args.drive_root),
                max_nat_train=n_anc,
                max_nat_dev=160,
                num_train_quads=200,
                num_dev_quads=40,
                num_hard_train=200,
                num_hard_dev=40,
                num_concept_train=200,
                num_concept_dev=32,
                extract_batch=max(16, int(args.extract_batch)),
            )
        else:
            raise FileNotFoundError(
                f"distill-canon requires natural teacher cache at {cache_dir} "
                f"(or pass --auto-anchor-size 2048 to auto-build a fast ~1-min anchor cache)"
            )

    raw_dirs = args.trained_dir if isinstance(args.trained_dir, list) else [args.trained_dir]
    trained_dirs = [Path(d) for d in raw_dirs]
    arm_dir = _resolve_arm_dir(args.arm, trained_dirs, Path(args.drive_root))

    cfg_raw = json.loads((arm_dir / "config.json").read_text(encoding="utf-8"))
    ecfg = _load_encoder_config_from_doc(cfg_raw)
    tr_raw = dict(cfg_raw.get("train", {}))

    # Build/load compact 664-pair canonical teacher cache BEFORE loading DiT!
    canon_cache_dir = Path(args.canon_cache_dir)
    reuse_dirs = [cache_dir]
    for extra in (
        Path("/content/seft-comb-cache-v65"),
        Path("/content/seft-comb-cache-v6"),
        Path("/content/seft-comb-cache-v5"),
    ):
        if extra.is_dir() and extra not in reuse_dirs:
            reuse_dirs.append(extra)
    build_or_load_canonical_pair_cache(
        canon_cache_dir,
        num_train_pairs=args.canon_train_pairs,
        num_dev_pairs=args.canon_dev_pairs,
        v8_multimode=bool(getattr(args, "canon_v8", False) or ecfg.is_v8),
        reuse_cache_dirs=reuse_dirs,
        extract_batch=args.extract_batch,
    )
    neg_4096 = _load_or_extract_negative_state(cache_dir, Path(args.work_dir), Path(args.drive_root))

    cache_dev = _resolve_cache_device(args.cache_device, cache_dir, max_gpu_gib=22.0)
    print(f"TEACHER_BANK_DEVICE: {cache_dev}", flush=True)
    nat_bank = TeacherFeatureBank(cache_dir, device=cache_dev)
    canon_bank = CanonicalPairBank(canon_cache_dir, device=cache_dev)

    # Load frozen MOSS DiT ONCE; if --dmd-repo is set, merge DMD LoRA BEFORE creating MultiDepthDiTReadout
    # so both K/V projections AND 42-layer velocity Jacobian match the exact 8-step DataSpace DMD manifold!
    api = load_pinned_pipeline_module()
    dit = load_moss_component(api, "transformer", device="cuda").eval().requires_grad_(False)
    dmd_repo = str(getattr(args, "dmd_repo", "") or "").strip()
    dmd_bundle: dict[str, Any] | None = None
    if dmd_repo:
        dmd_bundle = load_and_apply_dmd_bundle(
            dit, dmd_repo, lora_strength=float(getattr(args, "dmd_lora_strength", 1.0))
        )
        lm = dmd_bundle.get("lora_merge", {})
        ds_steps = len(dmd_bundle.get("dataspace", {}).get("step_codes", []))
        print(
            f"CANON_DMD_LOADED: {dmd_repo} | steps={ds_steps} | "
            f"lora_merged={lm.get('merged_targets', 0)} ({lm.get('unmatched_count', 0)} unmatched) | "
            f"fp32_time_emb={'time_embedding' in dmd_bundle}",
            flush=True,
        )
    dit_readout = MultiDepthDiTReadout(dit, probe_layers=(0, 10, 21, 31, 41)).to("cuda").eval()

    # Optional Quantized-DiT Pre-Compensation (`--student-dit-quant boundary_attn_fp8|boundary_attn_int8`):
    # Keep gold teacher `dit` in unquantized BF16 while student encoder gradients pass through the
    # deployed quantized P2 DiT (`v_stu(P2) -> v_tea(BF16)`), teaching the 2B encoder to pre-cancel
    # P2's systematic quantization error at zero extra inference cost!
    student_dit = None
    sdit_quant = str(getattr(args, "student_dit_quant", "none") or "none")
    if sdit_quant != "none":
        import copy as _copy
        from .dit_v8 import apply_dit_mixed_precision

        student_dit = _copy.deepcopy(dit).eval().requires_grad_(False)
        sq_stats = apply_dit_mixed_precision(student_dit, profile=sdit_quant)
        print(f"STUDENT_DIT_QUANT_APPLIED ({sdit_quant}): {sq_stats}", flush=True)

    backbone = load_qwen_text_backbone(
        backbone=ecfg.backbone, keep_layers=ecfg.keep_layers, device="cuda"
    )
    model = MossCombEncoder(ecfg, backbone).to("cuda")
    model.load_trainable_state_dict(load_file(str(arm_dir / "best_delta.safetensors"), device="cuda"))

    body_raw_end = (
        args.body_raw_end
        if args.body_raw_end >= 0.0
        else float(tr_raw.get("body_raw_end_weight", 0.25 if ecfg.arm.startswith(("v4_", "v6_", "v7_", "v8_")) else 1.0))
    )
    tcfg = TrainConfig(
        arm=ecfg.arm,
        backbone=ecfg.backbone,
        steps=int(tr_raw.get("steps", 8000)),
        batch_size=args.anchor_batch_size,
        head_lr=args.head_lr if args.head_lr > 0 else float(tr_raw.get("head_lr", 3e-4)),
        backbone_lr=args.backbone_lr if args.backbone_lr > 0 else float(tr_raw.get("backbone_lr", 8e-5)),
        seed=args.seed,
        backbone_mode=ecfg.backbone_mode,
        lora_rank=ecfg.lora_rank,
        lora_alpha=ecfg.lora_alpha,
        unfreeze_from_layer=ecfg.unfreeze_from_layer,
        body_raw_end_weight=body_raw_end,
        dit_probe_layers=dit_readout.probe_layers,
        dit_svd_raw=bool(tr_raw.get("dit_svd_raw", ecfg.is_v7)),
        length_bucketed=True,
        balance_lang=False,
    )

    skip_neg = () if dmd_bundle is not None else (
        tuple(args.slg_skip) if args.slg_skip is not None else ((22,) if ecfg.is_v7 else ())
    )
    emit_plan = bool((args.emit_plan_tokens or ecfg.is_v7) and not args.no_emit_plan_tokens)
    use_time_adp = bool((args.use_time_adapter or ecfg.is_v7) and not args.no_time_adapter)

    # Smart default suffix in DMD / P2-quant mode so sibling runs never collide
    eff_suffix = str(args.canon_tag_suffix)
    if eff_suffix == "_canon":
        if dmd_bundle is not None:
            eff_suffix = "_dmd8" if str(args.arm).endswith("_canon") else "_canon_dmd8"
        if sdit_quant != "none":
            q_tag = "_p2fp8" if sdit_quant == "boundary_attn_fp8" else "_p2int8"
            if dmd_bundle is not None and str(args.arm).endswith("_dmd8"):
                eff_suffix = q_tag
            else:
                eff_suffix = f"{eff_suffix}{q_tag}"

    out_dir = Path(args.work_dir) / "trained_arms"
    out_dir.mkdir(parents=True, exist_ok=True)
    canon_summary = run_canonical_super_distillation(
        model,
        dit,
        nat_bank,
        canon_bank,
        out_dir,
        tcfg,
        dit_readout=dit_readout,
        neg_4096=neg_4096,
        skip_negative=skip_neg,
        emit_plan_tokens=emit_plan,
        use_time_adapter=use_time_adp,
        dmd_bundle=dmd_bundle,
        student_dit=student_dit,
        student_dit_quant_name=sdit_quant,
        student_dit_quant_prob=float(getattr(args, "student_dit_quant_prob", 0.75)),
        w_nat_vel=float(getattr(args, "w_nat_vel", -1.0)),
        device="cuda",
        arm_tag=args.arm,
        canon_steps=args.canon_steps,
        canon_batch_size=args.canon_batch_size,
        anchor_batch_size=args.anchor_batch_size,
        canon_resolution=args.canon_resolution,
        canon_lr_scale=args.canon_lr_scale,
        w_canon_vel=args.w_canon_vel,
        w_canon_suf=args.w_canon_suf,
        w_anchor_raw=args.w_anchor_raw,
        w_anchor_ref=args.w_anchor_ref,
        w_anchor_kv=args.w_anchor_kv,
        canon_grad_clip=args.canon_grad_clip,
        canon_eval_every=args.canon_eval_every,
        canon_tag_suffix=eff_suffix,
    )

    drive_ckpt = Path(args.drive_root) / "seft-comb" / "trained_arms"
    canon_tag = f"{args.arm}{eff_suffix}"
    if drive_ckpt.parent.parent.is_dir() and (out_dir / canon_tag).is_dir():
        dst_arm = drive_ckpt / canon_tag
        dst_arm.mkdir(parents=True, exist_ok=True)
        for fname in ("best_delta.safetensors", "config.json", "summary.json", "history.json"):
            src_f = out_dir / canon_tag / fname
            if src_f.is_file():
                atomic_write(dst_arm / fname, lambda p, _s=src_f: p.write_bytes(_s.read_bytes()))
        print(f"BACKUP_TO_DRIVE: {dst_arm}", flush=True)

    del dit, dit_readout, model, backbone, nat_bank, canon_bank
    _cleanup_gpu()
    _archive_results(out_dir, "seft-comb-train-logs.zip", Path(args.drive_root) / "seft-comb")
    print("CANON_DISTILL_SUMMARY:", canon_summary, flush=True)


def cmd_prune_dit(args) -> None:
    """DiT Priority 4: Build & self-distill `MOSS-DiT-Lite` (42L -> 32L, FFN 8192 -> 6144).

    Works on BOTH Stock MOSS-Image DiT AND 8-step DataSpace DMD (`--dmd-repo base8` recommended:
    prunes & recovers an 8-step 32L×6144 Lite DiT in one shot on 96 GiB Blackwell G4!).
    """
    from .dit_v8 import (
        build_pruned_dit_lite,
        profile_dit_redundancy,
        run_dit_lite_distillation,
    )
    from .batched_render import refine_text_once

    cache_dir = Path(args.cache_dir)
    if not (cache_dir / "cache_meta.json").is_file():
        found_alt = None
        for cand in (
            Path("/content/seft-comb-cache-v8"),
            Path("/content/seft-comb-cache-v65"),
            Path("/content/seft-comb-cache-dmd-anchor"),
            Path("/content/seft-comb-cache-v6"),
        ):
            if (cand / "cache_meta.json").is_file():
                found_alt = cand
                break
        if found_alt is not None:
            print(f"AUTO_CACHE_FOUND: reusing teacher cache at {found_alt}", flush=True)
            cache_dir = found_alt
        elif int(args.auto_anchor_size) > 0:
            n_anc = int(args.auto_anchor_size)
            print(f"AUTO_BUILD_DIT_LITE_CACHE: building compact bilingual anchor cache ({n_anc} nat + 200 quads + 200 hard)...", flush=True)
            build_or_load_teacher_cache(
                cache_dir,
                Path(args.drive_root),
                max_nat_train=n_anc,
                max_nat_dev=160,
                num_train_quads=200,
                num_dev_quads=40,
                num_hard_train=200,
                num_hard_dev=40,
                extract_batch=max(16, int(args.extract_batch)),
            )
        else:
            raise FileNotFoundError(f"prune-dit requires teacher cache at {cache_dir} (or --auto-anchor-size 2048)")

    cache_dev = _resolve_cache_device(args.cache_device, cache_dir, max_gpu_gib=18.0)
    bank = TeacherFeatureBank(cache_dir, device=cache_dev)

    api = load_pinned_pipeline_module()
    teacher_dit = load_moss_component(api, "transformer", device="cuda").eval().requires_grad_(False)
    dmd_repo = str(getattr(args, "dmd_repo", "") or "").strip()
    dmd_bundle: dict[str, Any] | None = None
    if dmd_repo:
        dmd_bundle = load_and_apply_dmd_bundle(
            teacher_dit, dmd_repo, lora_strength=float(getattr(args, "dmd_lora_strength", 1.0))
        )
        print(f"DIT_LITE_DMD_LOADED: {dmd_repo} (steps={len(dmd_bundle.get('dataspace', {}).get('step_codes', []))})", flush=True)

    # Profile BI + FFN saliency on 24 balanced prompts from bank
    prof_ids = list(bank.train_indices[: min(24, len(bank.train_indices))])
    h = args.resolution // 16
    refined_prof: list[torch.Tensor] = []
    with torch.no_grad():
        for idx in prof_ids:
            bt = bank.collate([idx], torch.device("cuda"))
            L = int(bt["lengths"][0].item())
            refined_prof.append(refine_text_once(teacher_dit, bt["y"][0, :L], h, h))
    prof = profile_dit_redundancy(
        teacher_dit, refined_prof, dmd_bundle=dmd_bundle, resolution=args.resolution, seed=args.seed
    )
    del refined_prof

    student_dit, manifest = build_pruned_dit_lite(
        teacher_dit,
        prof,
        target_layers=args.target_layers,
        target_ffn_dim=args.target_ffn_dim,
        protect_first=args.protect_first,
        protect_last=args.protect_last,
    )
    print(
        f"DIT_LITE_PRUNED: layers {manifest['orig_layers']}->{len(manifest['keep_layers'])} "
        f"(dropped={manifest['dropped_layers']}), ffn {manifest['orig_ffn_dim']}->{manifest['target_ffn_dim']}, "
        f"params {manifest['orig_params']/1e9:.2f}B->{manifest['lite_params']/1e9:.2f}B "
        f"(-{manifest['param_reduction_frac']*100:.1f}%)",
        flush=True,
    )

    out_dir = Path(args.work_dir) / "dit_lite" / args.lite_name
    neg_4096 = _load_or_extract_negative_state(cache_dir, Path(args.work_dir), Path(args.drive_root))
    res_tuple = tuple(int(r) for r in args.resolutions) if getattr(args, "resolutions", None) else None
    summary = run_dit_lite_distillation(
        teacher_dit,
        student_dit,
        manifest,
        bank,
        out_dir,
        dmd_bundle=dmd_bundle,
        neg_4096=neg_4096,
        steps=args.steps,
        batch_size=args.batch_size,
        resolution=args.resolution,
        resolutions=res_tuple,
        lr=args.lr,
        w_vel=args.w_vel,
        w_delta=args.w_delta,
        w_hidden=args.w_hidden,
        eval_every=args.eval_every,
        seed=args.seed,
        device="cuda",
    )

    drive_lite = Path(args.drive_root) / "seft-comb" / "dit_lite" / args.lite_name
    if drive_lite.parent.parent.parent.is_dir():
        drive_lite.mkdir(parents=True, exist_ok=True)
        for fname in ("dit_lite.safetensors", "prune_manifest.json", "summary.json", "history.json"):
            src_f = out_dir / fname
            if src_f.is_file():
                atomic_write(drive_lite / fname, lambda p, _s=src_f: p.write_bytes(_s.read_bytes()))
        print(f"BACKUP_DIT_LITE_TO_DRIVE: {drive_lite}", flush=True)

    del teacher_dit, student_dit, bank
    _cleanup_gpu()
    _archive_results(out_dir, f"seft-comb-dit-lite-{args.lite_name}.zip", Path(args.drive_root) / "seft-comb")
    print("DIT_LITE_SUMMARY:", summary, flush=True)


def _resolve_arm_dir(arm: str, trained_dirs: list[Path], drive_root: Path) -> Path:
    """Resolve an arm checkpoint dir across one or more local trained_dirs plus Drive fallback."""
    search_roots = list(trained_dirs)
    drive_arms = drive_root / "seft-comb" / "trained_arms"
    if drive_arms not in search_roots:
        search_roots.append(drive_arms)
    for root in search_roots:
        cand = root / arm
        if (cand / "best_delta.safetensors").is_file() and (cand / "config.json").is_file():
            return cand
    raise FileNotFoundError(
        f"Checkpoint not found for {arm}; searched {[str(r / arm) for r in search_roots]}"
    )


def cmd_eval_arms(args) -> None:
    """Evaluate Qwen + trained arms (mixing 0.8B/2B seamlessly + Liquid_H6 + T-sweep + do(slot=0) + INT4/AWQ)."""
    rows = _build_eval_rows(
        args.families,
        include_wild=not args.no_wild,
        include_hard_wild=args.hard_wild,
        full_256=args.full_256,
    )
    eff_dit, eff_vae, eff_judge = _resolve_eval_batches(args.dit_batch, args.vae_batch, args.judge_batch)
    print(
        f"EVAL_START {args.eval_name}: {len(rows)} prompts, arms={args.arms}, "
        f"dit_batch={eff_dit}, vae_batch={eff_vae}, judge_batch={eff_judge}",
        flush=True,
    )
    eval_dir = Path(args.work_dir) / args.eval_name
    eval_dir.mkdir(parents=True, exist_ok=True)
    write_json(eval_dir / "rows.json", rows)

    raw_dirs = args.trained_dir if isinstance(args.trained_dir, list) else [args.trained_dir]
    trained_dirs = [Path(d) for d in raw_dirs]

    qwen_conds, neg_cond = _encode_teacher_for_rows(rows, eval_dir / "cond_cache")
    conditions: dict[str, dict[str, torch.Tensor]] = {r["id"]: {} for r in rows}
    arm_names: list[str] = []
    arm_meta: dict[str, Any] = {}

    # Optional calibration bank & DiT readout for AWQ / SEFT-17/18 quantization
    calib_bank = None
    dit_readout = None
    needs_calib = bool(args.quantize_arms) and any(
        m in ("seft_jacobian", "seft_gn", "awq_rtn", "awq_seft_gn") for m in args.quant_methods
    )
    needs_dit_ro = bool(args.quantize_arms) and any(
        m in ("seft_jacobian", "seft_gn", "awq_seft_gn") for m in args.quant_methods
    )
    if needs_calib:
        cache_dir = Path(args.cache_dir)
        if not (cache_dir / "cache_meta.json").is_file():
            for alt_cache in (
                Path("/content/seft-comb-cache-v65"),
                Path("/content/seft-comb-cache-v6"),
                Path("/content/seft-comb-cache-v5"),
                Path("/content/seft-comb-cache-v4"),
                Path("/content/seft-comb-cache-full31k"),
                Path("/content/seft-comb-cache-full"),
            ):
                if (alt_cache / "cache_meta.json").is_file():
                    print(f"CALIB_CACHE_FALLBACK: using {alt_cache} (requested {cache_dir} missing)", flush=True)
                    cache_dir = alt_cache
                    break
            else:
                raise FileNotFoundError(
                    f"Quantization calibration requires teacher cache with cache_meta.json; not found at {cache_dir}"
                )
        calib_bank = TeacherFeatureBank(cache_dir, device="cpu")
        if needs_dit_ro:
            dit_readout = build_multidepth_readout("cuda")

    for arm in args.arms:
        if arm == "Qwen":
            arm_names.append("Qwen")
            for r in rows:
                conditions[r["id"]]["Qwen"] = qwen_conds[r["id"]]
            arm_meta["Qwen"] = {"arm": "Qwen3.5-9B"}
            continue

        if arm == "Liquid_H6":
            liq_dir = Path(args.liquid_h6_dir) if args.liquid_h6_dir else None
            conds, meta = encode_liquid_h6_for_rows(
                rows, Path(args.drive_root), release_dir=liq_dir, device="cuda"
            )
            arm_names.append("Liquid_H6")
            arm_meta["Liquid_H6"] = meta
            for r in rows:
                conditions[r["id"]]["Liquid_H6"] = conds[r["id"]]
            continue

        arm_dir = _resolve_arm_dir(arm, trained_dirs, Path(args.drive_root))

        # Standard eval (optionally skipped when --quantize-only is set for a quantized arm)
        skip_bf16 = bool(getattr(args, "quantize_only", False) and arm in args.quantize_arms and args.quant_methods)
        if not skip_bf16:
            conds, meta = _encode_student_for_rows(rows, arm_dir, num_loops=args.eval_loops)
            arm_names.append(arm)
            arm_meta[arm] = meta
            for r in rows:
                conditions[r["id"]][arm] = conds[r["id"]]

        # Optional variable-T test-time scaling sweep on looped arms
        if args.loop_sweep and arm in args.sweep_arms:
            for t_val in args.loop_sweep:
                if t_val == args.eval_loops:
                    continue
                tag = f"{arm}_T{t_val}"
                c_t, m_t = _encode_student_for_rows(rows, arm_dir, num_loops=t_val)
                arm_names.append(tag)
                arm_meta[tag] = m_t
                for r in rows:
                    conditions[r["id"]][tag] = c_t[r["id"]]

        # Optional COMB do(slot=0) causal ablation test
        if args.do_slot_ablation and "comb" in arm:
            tag = f"{arm}_doSlot0"
            c_ab, m_ab = _encode_student_for_rows(
                rows, arm_dir, num_loops=args.eval_loops, ablate_slots=True
            )
            arm_names.append(tag)
            arm_meta[tag] = m_ab
            for r in rows:
                conditions[r["id"]][tag] = c_ab[r["id"]]

        # Optional AWQ / SEFT 17-18 INT4 / mixed INT4+INT8 quantization comparison
        if arm in args.quantize_arms:
            prefix_map = {
                "none": "int4",
                "attn_head_int8": "mixed",
                "attn_bridge_int8": "sub1g",
                "gdn_attn_head_int8": "gdn8",
                "gdn_attn_head_emb_int8": "gdn8emb8",
                "all_int8": "all8",
            }
            q_prefix = prefix_map.get(args.mixed_precision, "mixed")
            for qm in args.quant_methods:
                tag = f"{arm}_{q_prefix}_{qm}"
                sens_out = (
                    arm_dir / f"sensitivities_{qm}.safetensors"
                    if (args.save_sensitivities and qm in ("seft_jacobian", "seft_gn", "awq_seft_gn"))
                    else None
                )
                awq_out = (
                    arm_dir / "awq_scales.safetensors"
                    if (args.save_sensitivities and qm.startswith("awq_"))
                    else None
                )
                c_q, m_q = _encode_student_for_rows(
                    rows,
                    arm_dir,
                    num_loops=args.eval_loops,
                    quantize_mode=qm,
                    calib_bank=calib_bank,
                    dit_readout=dit_readout,
                    save_sensitivities_path=sens_out,
                    save_awq_scales_path=awq_out,
                    keep_readout_fp16=not args.quantize_readout,
                    mixed_precision=args.mixed_precision,
                    hadamard_block=args.hadamard_block,
                    hadamard_seed=args.hadamard_seed,
                )
                # Mirror saved sensitivities / AWQ scales to Drive alongside arm checkpoint for local MLX export
                drive_arm = Path(args.drive_root) / "seft-comb" / "trained_arms" / arm
                if drive_arm.parent.parent.parent.is_dir():
                    for extra_f in (sens_out, awq_out):
                        if extra_f is not None and extra_f.is_file():
                            drive_arm.mkdir(parents=True, exist_ok=True)
                            dst_f = drive_arm / extra_f.name
                            atomic_write(dst_f, lambda p, _s=extra_f: p.write_bytes(_s.read_bytes()))
                            print(f"BACKUP_QUANT_ASSET_TO_DRIVE: {dst_f}", flush=True)
                arm_names.append(tag)
                arm_meta[tag] = m_q
                for r in rows:
                    conditions[r["id"]][tag] = c_q[r["id"]]

    del calib_bank, dit_readout
    _cleanup_gpu()

    render_settings = _build_render_settings(args)
    arm_settings: dict[str, dict[str, Any]] | None = None
    if getattr(args, "speed_bench", False):
        # Expand each arm into 3 rendering profiles sharing identical precomputed text conditions!
        expanded_arms: list[str] = []
        arm_settings = {}
        sb_steps = int(args.steps) if args.steps > 0 else 20
        sb_max_skip = int(args.taylor_max_skip) if int(args.taylor_max_skip) > 0 else (2 if sb_steps <= 25 else 3)
        taylor_cfg = {
            "steps": sb_steps,
            "cfg": float(args.cfg) if args.cfg >= 0.0 else 3.0,
            "cfg_truncation": float(args.cfg_truncation) if args.cfg_truncation < 1.0 else 0.60,
            "cfg_dyn_thresh": float(args.cfg_dyn_thresh) if args.cfg_dyn_thresh > 0.0 else 0.16,
            "cfg_dyn_min_frac": max(float(args.cfg_dyn_min_frac), 0.50) if args.cfg_dyn_thresh <= 0.0 else float(args.cfg_dyn_min_frac),
            "step_cache": args.step_cache if args.step_cache != "off" else "taylorseer",
            # 0.0 -> auto step-adaptive scaling in BatchedStepCache (e.g. 0.045 * 50/20 = 0.1125 at 20 steps!)
            "step_cache_threshold": float(args.step_cache_threshold),
            "taylor_order": int(args.taylor_order),
            "taylor_max_skip": sb_max_skip,
            "taylor_warmup": int(args.taylor_warmup),
            "dmd_repo": "",
        }
        dmd_cfg = {
            "dmd_repo": str(args.dmd_repo or args.speed_bench_dmd or DEFAULT_DMD_REPO),
            "dmd_lora_strength": float(args.dmd_lora_strength),
            "steps": 8,
            "cfg": 1.0,
            "skip_negative": [],
        }
        stock_cfg = {
            "steps": int(args.steps) if args.steps > 0 else 20,
            "cfg": float(args.cfg) if args.cfg >= 0.0 else 3.0,
            "cfg_truncation": 1.0,
            "cfg_dyn_thresh": 0.0,
            "step_cache": "off",
            "dmd_repo": "",
        }
        for base_arm in arm_names:
            t_arm = f"{base_arm}__taylor"
            d_arm = f"{base_arm}__dmd8"
            expanded_arms.extend([base_arm, t_arm, d_arm])
            arm_settings[base_arm] = dict(stock_cfg)
            arm_settings[t_arm] = dict(taylor_cfg)
            arm_settings[d_arm] = dict(dmd_cfg)
            arm_meta[t_arm] = {**arm_meta.get(base_arm, {}), "speed_profile": "taylorseer_dyncfg"}
            arm_meta[d_arm] = {**arm_meta.get(base_arm, {}), "speed_profile": "dmd8"}
            for r in rows:
                c_ref = conditions[r["id"]][base_arm]
                conditions[r["id"]][t_arm] = c_ref
                conditions[r["id"]][d_arm] = c_ref
        arm_names = expanded_arms

    write_json(eval_dir / "arm_meta.json", arm_meta)

    render_stats = render_jobs_batched(
        eval_dir,
        rows,
        arm_names,
        args.seeds,
        conditions,
        neg_cond,
        dit_batch=eff_dit,
        vae_batch=eff_vae,
        settings=render_settings,
        arm_settings=arm_settings,
        run_id=args.eval_name,
        verify_parity=True,
        compile_dit=args.compile,
    )
    write_json(eval_dir / "render_stats.json", render_stats)

    ratings, _ = evaluate_render_dir(
        eval_dir, rows, arm_names, args.seeds, judge_batch=eff_judge
    )
    _summarize_and_analyze(eval_dir, rows, arm_names, args.seeds, ratings)
    _archive_results(eval_dir, f"seft-comb-{args.eval_name}.zip", Path(args.drive_root) / "seft-comb")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SEFT-COMB MOSS-Image Colab Pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--drive-root", default="/content/drive/MyDrive/moss-distill")
        sp.add_argument("--work-dir", default="/content/seft-comb-work")
        sp.add_argument("--cache-dir", default="/content/seft-comb-cache")
        sp.add_argument("--no-tf32", action="store_true", help="Disable TF32 on FP32 matmuls")
        sp.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True)")

    # 1. phase1-baseline
    p1 = sub.add_parser("phase1-baseline", help="Run fast batched Qwen-9B SEFT 12-13 baseline")
    add_common(p1)
    p1.add_argument("--families", type=int, nargs="+", default=[0])
    p1.add_argument("--seeds", type=int, nargs="+", default=[13711])
    p1.add_argument("--dit-batch", type=int, default=0, help="0=auto (16 on 96G Blackwell, 8 otherwise)")
    p1.add_argument("--vae-batch", type=int, default=0, help="0=auto (8 on 96G Blackwell, 4 otherwise)")
    p1.add_argument("--judge-batch", type=int, default=0, help="0=auto (48 on 96G Blackwell, 24 otherwise)")
    p1.add_argument("--no-wild", action="store_true")
    p1.add_argument("--hard-wild", action="store_true", help="Include 8 hard bilingual wild prompts (h00..h07)")
    p1.add_argument("--full-256", action="store_true")
    _add_render_accel_args(p1, with_speed_bench=False)
    p1.set_defaults(func=cmd_phase1_baseline)

    # 2. prepare-cache
    p2 = sub.add_parser("prepare-cache", help="Extract exact same-length Qwen3.5-9B teacher cache")
    add_common(p2)
    p2.add_argument("--max-nat-train", type=int, default=12000)
    p2.add_argument("--max-nat-dev", type=int, default=600)
    p2.add_argument("--train-quads", type=int, default=600)
    p2.add_argument("--dev-quads", type=int, default=80)
    p2.add_argument("--hard-train", type=int, default=0, help="Targeted v4 hard compositional/JSON train prompts")
    p2.add_argument("--hard-dev", type=int, default=0, help="Targeted v4 hard compositional/JSON dev prompts")
    p2.add_argument("--concept-train", type=int, default=0, help="v6 Innovation-3 Zipf-flattened visual concept encyclopedia train prompts (recommended: 4000)")
    p2.add_argument("--concept-dev", type=int, default=0, help="v6 Innovation-3 visual concept encyclopedia dev prompts (recommended: 240)")
    p2.add_argument("--open-train", type=int, default=0, help="v6.5 stratified SFW cyberlangke open-domain train prompts (e.g. 16000)")
    p2.add_argument("--open-dev", type=int, default=0, help="v6.5 stratified SFW cyberlangke open-domain dev prompts (e.g. 400)")
    p2.add_argument("--char-train", type=int, default=0, help="v6.5 MOSS Character Catalog train prompts (e.g. 12000 across top 5000 chars)")
    p2.add_argument("--char-dev", type=int, default=0, help="v6.5 MOSS Character Catalog held-out dev prompts (e.g. 400)")
    p2.add_argument("--char-top-k", type=int, default=5000, help="Top-K characters to sample from catalog (5000 for v6.5, 15000 for v8)")
    p2.add_argument("--dense-train", type=int, default=0, help="v8 Dense visual captions (google/docci + allenai/pixmo-cap) train prompts (e.g. 20000)")
    p2.add_argument("--dense-dev", type=int, default=0, help="v8 Dense visual captions dev prompts (e.g. 400)")
    p2.add_argument("--ocr-train", type=int, default=0, help="v8 Bilingual multi-line OCR / poster / JSON layout train prompts (e.g. 12000)")
    p2.add_argument("--ocr-dev", type=int, default=0, help="v8 Bilingual OCR / poster dev prompts (e.g. 300)")
    p2.add_argument("--reuse-cache", default="", help="Optional existing cache dir to reuse already-extracted Qwen-9B states")
    p2.add_argument("--extract-batch", type=int, default=16)
    p2.set_defaults(func=cmd_prepare_cache)

    # 3. train
    p3 = sub.add_parser("train", help="Train Qwen3.5-0.8B/2B + Pyramid/Bidir/COMB ablation arms")
    add_common(p3)
    p3.add_argument("--arms", nargs="+", choices=list(VALID_ARMS), default=list(VALID_ARMS))
    p3.add_argument("--backbone", choices=list(VALID_BACKBONES), default="qwen35_08b")
    p3.add_argument("--arm-prefix", default="", help="Optional prefix for saved arm dir names (e.g. 'v4f_')")
    p3.add_argument("--steps", type=int, default=2400)
    p3.add_argument("--batch-size", type=int, default=16)
    p3.add_argument("--quad-batch", type=int, default=4)
    p3.add_argument("--quad-every", type=int, default=2)
    p3.add_argument("--head-lr", type=float, default=3e-4)
    p3.add_argument("--backbone-lr", type=float, default=6e-5)
    p3.add_argument("--backbone-mode", choices=["lora", "partial", "frozen", "full"], default="lora")
    p3.add_argument("--lora-rank", type=int, default=0, help="0 -> auto (64 for v8_*, 32 otherwise)")
    p3.add_argument("--lora-alpha", type=float, default=0.0, help="0 -> auto 2 * lora_rank")
    p3.add_argument("--unfreeze-from", type=int, default=16)
    p3.add_argument("--neuro-evict-frac", type=float, default=-1.0, help="v8 Targeted Neurogenesis FFN code/math eviction frac (<0 -> auto: 0.30 for v8_*, 0 otherwise)")
    p3.add_argument("--eval-every", type=int, default=300)
    p3.add_argument("--seed", type=int, default=2026)
    p3.add_argument("--no-dit-readout", action="store_true")
    p3.add_argument(
        "--dit-probes",
        type=int,
        choices=[0, 3, 5, 42],
        default=0,
        help="0=auto (42 stratified for v4_*/v6_*, 5 for v3_*, 3 otherwise); 42=all 42 DiT layers sampled per step",
    )
    p3.add_argument("--sample-probes", type=int, default=0, help="Random stratified DiT probes/step (0=auto 5 when --dit-probes 42)")
    p3.add_argument("--dit-fisher", action="store_true", help="v6 Innovation-2: calibrate & apply offline 42L DiT CFG-Jacobian Fisher weights (auto ON for v6_*/v7_*)")
    p3.add_argument("--no-dit-fisher", action="store_true", help="Disable auto DiT Fisher weighting on v6_*/v7_* arms")
    p3.add_argument("--fisher-samples", type=int, default=32, help="Number of balanced dev prompts for one-time offline DiT Fisher calibration")
    p3.add_argument("--pyramid-taps", type=int, nargs="+", default=None, help="Optional override for pyramid tap layers (e.g. 3 7 11 15 19 for all-6 Full-Attn taps)")
    p3.add_argument("--dit-svd-raw", action="store_true", help="v7 Innovation-1: 4096->3072 SVD row-space raw_loss (auto ON for v7_*)")
    p3.add_argument("--no-dit-svd-raw", action="store_true", help="Disable auto SVD row-space raw_loss on v7_* arms")
    p3.add_argument("--dit-text-traj", action="store_true", help="Experimental opt-in 42L pure-text trajectory supervision (OFF by default in v7.1)")
    p3.add_argument("--no-dit-text-traj", action="store_true", help="Explicitly disable 42L pure-text trajectory supervision (already OFF by default)")
    p3.add_argument("--w-text-traj", type=float, default=0.25, help="Weight for experimental 42L pure-text trajectory loss")
    p3.add_argument("--text-traj-every", type=int, default=3, help="Apply experimental 42L pure-text trajectory every N steps (coprime with quad_every=2)")
    p3.add_argument("--asym-kv", action="store_true", help="v7 Innovation-5: direction-focused K + norm+direction V loss (auto ON for v7_*)")
    p3.add_argument("--no-asym-kv", action="store_true", help="Disable auto asymmetric K/V loss on v7_* arms")
    p3.add_argument("--slg-skip", type=int, nargs="*", default=None, help="v7 Innovation-4a: MOSS SLG negative-branch skip layers (default [22] for v7_*, [] otherwise)")
    p3.add_argument("--body-raw-end", type=float, default=-1.0, help="<0=auto (0.25 for v4_*/v6_*/v7_*, 0.02 for v3_*, 1.0 otherwise)")
    p3.add_argument("--grad-checkpoint", action="store_true", help="Enable backbone gradient checkpointing")
    p3.add_argument("--no-length-bucket", action="store_true", help="Disable length-bucketed batching")
    p3.add_argument(
        "--balance-lang",
        action="store_true",
        help="Opt-in in-batch mixed ZH/EN bucketing (1.25x upsample cap; default OFF = natural corpus)",
    )
    p3.add_argument("--no-balance-lang", action="store_true", help="Deprecated no-op alias (balance-lang is OFF by default)")
    p3.add_argument("--seft-loss", action="store_true", help="Enable SEFT-28 cross-scene loss on quad batches for all arms")
    p3.add_argument("--w-seft-pair", type=float, default=0.35)
    p3.add_argument("--w-seft-contrast", type=float, default=0.10)
    p3.add_argument("--w-seft-null", type=float, default=0.20)
    p3.add_argument("--qat-steps", type=int, default=0, help="Optional post-training STE QAT steps (saves sibling `<arm><suffix>`)")
    p3.add_argument("--qat-lr-scale", type=float, default=0.25, help="LR multiplier for STE QAT phase")
    p3.add_argument("--qat-mode", choices=list(VALID_QAT_MODES), default="auto", help="auto (-> lora_ste for LoRA arms), lora_ste, or full_ste")
    p3.add_argument("--qat-mixed", choices=list(VALID_MIXED_PROFILES), default="gdn_attn_head_int8")
    p3.add_argument("--qat-eval-every", type=int, default=200)
    p3.add_argument("--qat-tag-suffix", default="_qat", help="Sibling directory suffix for saved QAT checkpoint")
    p3.add_argument("--no-qat-warm-seft-gn", action="store_true", help="Skip Theorem-5 SEFT-GN warm-start before full_ste QAT")
    p3.add_argument("--cache-device", choices=["auto", "cpu", "cuda"], default="auto")
    # cache defaults if cache not built yet
    p3.add_argument("--max-nat-train", type=int, default=12000)
    p3.add_argument("--max-nat-dev", type=int, default=600)
    p3.add_argument("--train-quads", type=int, default=600)
    p3.add_argument("--dev-quads", type=int, default=80)
    p3.add_argument("--hard-train", type=int, default=0)
    p3.add_argument("--hard-dev", type=int, default=0)
    p3.add_argument("--concept-train", type=int, default=0)
    p3.add_argument("--concept-dev", type=int, default=0)
    p3.add_argument("--open-train", type=int, default=0)
    p3.add_argument("--open-dev", type=int, default=0)
    p3.add_argument("--char-train", type=int, default=0)
    p3.add_argument("--char-dev", type=int, default=0)
    p3.add_argument("--reuse-cache", default="")
    p3.add_argument("--extract-batch", type=int, default=16)
    p3.set_defaults(func=cmd_train)

    # 3b. standalone qat (run extra QAT profiles on an existing Stage-1 checkpoint in ~7 min!)
    p3q = sub.add_parser("qat", help="Run standalone STE QAT on an existing trained arm checkpoint")
    add_common(p3q)
    p3q.add_argument("--trained-dir", nargs="+", default=["/content/seft-comb-work/trained_arms"])
    p3q.add_argument("--arm", required=True, help="Existing trained arm dir name (e.g. v41_v4_pyramid_bidir4)")
    p3q.add_argument("--qat-steps", type=int, default=1200)
    p3q.add_argument("--qat-lr-scale", type=float, default=0.30)
    p3q.add_argument("--qat-mode", choices=list(VALID_QAT_MODES), default="auto")
    p3q.add_argument("--qat-mixed", choices=list(VALID_MIXED_PROFILES), default="attn_head_int8")
    p3q.add_argument("--qat-eval-every", type=int, default=200)
    p3q.add_argument("--qat-tag-suffix", default="_qat48")
    p3q.add_argument("--no-qat-warm-seft-gn", action="store_true")
    p3q.add_argument("--batch-size", type=int, default=16)
    p3q.add_argument("--quad-batch", type=int, default=4)
    p3q.add_argument("--quad-every", type=int, default=4)
    p3q.add_argument("--head-lr", type=float, default=0.0, help="0 -> inherit from arm config.json")
    p3q.add_argument("--backbone-lr", type=float, default=0.0, help="0 -> inherit from arm config.json")
    p3q.add_argument("--seed", type=int, default=2026)
    p3q.add_argument("--no-dit-readout", action="store_true")
    p3q.add_argument("--dit-probes", type=int, choices=[0, 3, 5, 42], default=0)
    p3q.add_argument("--sample-probes", type=int, default=0)
    p3q.add_argument("--body-raw-end", type=float, default=-1.0)
    p3q.add_argument("--no-length-bucket", action="store_true")
    p3q.add_argument("--balance-lang", action="store_true")
    p3q.add_argument("--no-balance-lang", action="store_true")
    p3q.add_argument("--cache-device", choices=["auto", "cpu", "cuda"], default="auto")
    p3q.set_defaults(func=cmd_qat)

    # 3c. standalone distill-vel (Frozen-DiT 1-step velocity distillation on existing Stage-1 checkpoint)
    p3v = sub.add_parser(
        "distill-vel",
        help="Run Frozen-DiT 1-step flow-matching velocity distillation on an existing Stage-1 checkpoint",
    )
    add_common(p3v)
    p3v.add_argument("--trained-dir", nargs="+", default=["/content/seft-comb-work/trained_arms"])
    p3v.add_argument("--arm", required=True, help="Existing trained arm dir name (e.g. v4l_v4_pyramid_bidir4)")
    p3v.add_argument("--vel-steps", type=int, default=800)
    p3v.add_argument("--vel-batch-size", type=int, default=4, help="Micro-batch size (4 on A100, 6-8 on PRO 6000 96G)")
    p3v.add_argument("--vel-grad-accum", type=int, default=2)
    p3v.add_argument("--vel-resolution", type=int, default=384, help="Spatial resolution for velocity matching (multiple of 16)")
    p3v.add_argument("--vel-lr-scale", type=float, default=0.04)
    p3v.add_argument("--w-vel", type=float, default=1.0)
    p3v.add_argument("--w-anchor-raw", type=float, default=0.35)
    p3v.add_argument("--w-anchor-ref", type=float, default=1.0)
    p3v.add_argument("--vel-grad-clip", type=float, default=0.5)
    p3v.add_argument("--vel-eval-every", type=int, default=100)
    p3v.add_argument("--vel-tag-suffix", default="_vel")
    p3v.add_argument("--quad-every", type=int, default=4)
    p3v.add_argument("--head-lr", type=float, default=0.0, help="0 -> inherit from arm config.json")
    p3v.add_argument("--backbone-lr", type=float, default=0.0, help="0 -> inherit from arm config.json")
    p3v.add_argument("--body-raw-end", type=float, default=-1.0)
    p3v.add_argument("--seed", type=int, default=2026)
    p3v.add_argument("--cache-device", choices=["auto", "cpu", "cuda"], default="auto")
    p3v.set_defaults(func=cmd_distill_vel)

    # 3d. standalone distill-canon (v6 Innovation-5 Canonical-Prompt Super-Distillation comparison arm!)
    p3c = sub.add_parser(
        "distill-canon",
        help="v6 Innovation 5: Canonical-Prompt latent velocity + suffix super-distillation (saves <arm>_canon)",
    )
    add_common(p3c)
    p3c.add_argument("--trained-dir", nargs="+", default=["/content/seft-comb-work/trained_arms"])
    p3c.add_argument("--arm", required=True, help="Existing Stage-1 arm dir name (e.g. v6_2b_v6_interleaved_bidir4)")
    p3c.add_argument("--canon-cache-dir", default="/content/seft-comb-canon-v6")
    p3c.add_argument("--canon-train-pairs", type=int, default=600)
    p3c.add_argument("--canon-dev-pairs", type=int, default=64)
    p3c.add_argument("--canon-v8", action="store_true", help="v8 Multi-Mode Canonical Pairs (ordered color chains + nested spatial + JSON anti-leak; auto ON for v8_*)")
    p3c.add_argument("--canon-steps", type=int, default=600)
    p3c.add_argument("--canon-batch-size", type=int, default=4, help="Canonical micro-batch size (4-6 on PRO 6000 96G)")
    p3c.add_argument("--anchor-batch-size", type=int, default=8, help="Natural anchor micro-batch size")
    p3c.add_argument("--canon-resolution", type=int, default=384)
    p3c.add_argument("--canon-lr-scale", type=float, default=0.04)
    p3c.add_argument("--w-canon-vel", type=float, default=1.0)
    p3c.add_argument("--w-canon-suf", type=float, default=0.50)
    p3c.add_argument("--w-anchor-raw", type=float, default=0.35)
    p3c.add_argument("--w-anchor-ref", type=float, default=1.0)
    p3c.add_argument("--w-anchor-kv", type=float, default=0.50)
    p3c.add_argument("--canon-grad-clip", type=float, default=0.5)
    p3c.add_argument("--canon-eval-every", type=int, default=100)
    p3c.add_argument("--canon-tag-suffix", default="_canon")
    p3c.add_argument(
        "--dmd-repo",
        default="",
        help="Optional 8-step DataSpace DMD repo/dir or alias ('base8'/'sft8') for CFG=1 DMD8 manifold alignment",
    )
    p3c.add_argument("--dmd-lora-strength", type=float, default=1.0, help="Strength for 8-step DMD lora.safetensors")
    p3c.add_argument(
        "--student-dit-quant",
        choices=["none", "boundary_attn_int8", "boundary_attn_fp8"],
        default="none",
        help="Quantized-DiT Pre-Compensation: route student velocity through P2 quantized DiT while gold teacher stays BF16",
    )
    p3c.add_argument(
        "--student-dit-quant-prob",
        type=float,
        default=0.75,
        help="Probability of using quantized student DiT per train step (0.75 balances P2 pre-compensation + BF16 cross-compat; 1.0 = pure P2)",
    )
    p3c.add_argument(
        "--w-nat-vel",
        type=float,
        default=-1.0,
        help="Weight for natural-anchor DiT velocity alignment (<0 -> auto: 0.50 in --dmd-repo mode, 0.0 in stock mode)",
    )
    p3c.add_argument(
        "--auto-anchor-size",
        type=int,
        default=2048,
        help="If --cache-dir is missing, auto-build a fast compact bilingual anchor cache of this size (0=require prebuilt cache)",
    )
    p3c.add_argument("--slg-skip", type=int, nargs="*", default=None, help="v7 Innovation-4a: SLG skip layers on negative branch (auto [22] for v7_*)")
    p3c.add_argument("--emit-plan-tokens", action="store_true", help="v7 Innovation-2: emit pre-suffix <PLAN_1..4> registers directly to MOSS DiT (auto ON for v7_*)")
    p3c.add_argument("--no-emit-plan-tokens", action="store_true", help="Disable auto <PLAN_1..4> emission on v7_*")
    p3c.add_argument("--use-time-adapter", action="store_true", help="v7 Innovation-4b: train zero-init dual-phase TimestepConditionAdapter (auto ON for v7_*)")
    p3c.add_argument("--no-time-adapter", action="store_true", help="Disable auto TimestepConditionAdapter on v7_*")
    p3c.add_argument("--head-lr", type=float, default=0.0, help="0 -> inherit from arm config.json")
    p3c.add_argument("--backbone-lr", type=float, default=0.0, help="0 -> inherit from arm config.json")
    p3c.add_argument("--body-raw-end", type=float, default=-1.0)
    p3c.add_argument("--extract-batch", type=int, default=16)
    p3c.add_argument("--seed", type=int, default=2026)
    p3c.add_argument("--cache-device", choices=["auto", "cpu", "cuda"], default="auto")
    p3c.set_defaults(func=cmd_distill_canon)

    # 4. eval-arms
    p4 = sub.add_parser("eval-arms", help="Batched SEFT 12-13 eval + T-scaling + INT4/AWQ/mixed comparison")
    add_common(p4)
    p4.add_argument("--eval-name", default="eval_main")
    p4.add_argument("--trained-dir", nargs="+", default=["/content/seft-comb-work/trained_arms"], help="One or more trained_arms directories (with Drive fallback)")
    p4.add_argument("--liquid-h6-dir", default="", help="Optional explicit path to Liquid-H6 release dir")
    p4.add_argument("--arms", nargs="+", default=["Qwen", *VALID_ARMS])
    p4.add_argument("--families", type=int, nargs="+", default=[0])
    p4.add_argument("--seeds", type=int, nargs="+", default=[13711])
    p4.add_argument("--eval-loops", type=int, default=4)
    p4.add_argument("--loop-sweep", type=int, nargs="*", default=[])
    p4.add_argument("--sweep-arms", nargs="*", default=["arm4_loop_comb_seft"])
    p4.add_argument("--do-slot-ablation", action="store_true")
    p4.add_argument("--quantize-arms", nargs="*", default=[])
    p4.add_argument(
        "--quant-methods",
        nargs="*",
        default=["rtn", "seft_jacobian"],
        choices=["rtn", "hadamard_rtn", "seft_jacobian", "seft_gn", "awq_rtn", "awq_seft_gn"],
    )
    p4.add_argument("--hadamard-block", type=int, default=256, help="v6 Innovation-4 Hadamard block size for hadamard_rtn")
    p4.add_argument("--hadamard-seed", type=int, default=202606)
    p4.add_argument("--mixed-precision", choices=list(VALID_MIXED_PROFILES), default="none", help="Mixed INT4+INT8 profile (`gdn_attn_head_int8`, `gdn_attn_head_emb_int8`, `all_int8`, etc.)")
    p4.add_argument("--quantize-readout", action="store_true", help="Quantize readout.* to INT4 too (default keeps tiny readout in FP16)")
    p4.add_argument("--save-sensitivities", action="store_true", help="Save calibrated sensitivities / AWQ scales alongside arm checkpoint for MLX export")
    p4.add_argument("--dit-batch", type=int, default=0, help="0=auto (16 on 96G Blackwell, 8 otherwise)")
    p4.add_argument("--vae-batch", type=int, default=0, help="0=auto (8 on 96G Blackwell, 4 otherwise)")
    p4.add_argument("--judge-batch", type=int, default=0, help="0=auto (48 on 96G Blackwell, 24 otherwise)")
    p4.add_argument("--no-wild", action="store_true")
    p4.add_argument("--hard-wild", action="store_true", help="Include 8 hard bilingual wild prompts (h00..h07)")
    p4.add_argument("--full-256", action="store_true")
    _add_render_accel_args(p4, with_speed_bench=True)
    p4.set_defaults(func=cmd_eval_arms)

    # 5. prune-dit (DiT Priority 4: MOSS-DiT-Lite 42L->32L + FFN 8192->6144 + Frozen-42L Self-Distillation)
    p5 = sub.add_parser(
        "prune-dit",
        help="DiT Priority 4: Profile, prune (42->32L, FFN 8192->6144), and self-distill MOSS-DiT-Lite",
    )
    add_common(p5)
    p5.add_argument("--lite-name", default="moss_dit_lite_34l_dmd8", help="Output folder name under work_dir/dit_lite/")
    p5.add_argument("--target-layers", type=int, default=34, help="Number of DiT blocks to keep (out of 42; 34 recommended for 8-step DMD)")
    p5.add_argument("--target-ffn-dim", type=int, default=8192, help="Pruned FFN hidden dim (8192 keeps full FFN; 6144 prunes 25%% FFN)")
    p5.add_argument("--protect-first", type=int, default=3)
    p5.add_argument("--protect-last", type=int, default=3)
    p5.add_argument("--dmd-repo", default="", help="Optional 8-step DMD repo/alias ('base8'/'sft8') to build an 8-step DMD Lite DiT in one shot")
    p5.add_argument("--dmd-lora-strength", type=float, default=1.0)
    p5.add_argument("--steps", type=int, default=2000, help="Self-distillation recovery steps (FP32 master weights on 96G Blackwell G4)")
    p5.add_argument("--batch-size", type=int, default=4)
    p5.add_argument("--resolution", type=int, default=512, help="Dev eval spatial resolution")
    p5.add_argument("--resolutions", type=int, nargs="+", default=[384, 512, 768], help="Multi-resolution training schedule (prevents 384->1024 shift)")
    p5.add_argument("--lr", type=float, default=5e-5)
    p5.add_argument("--w-vel", type=float, default=1.0)
    p5.add_argument("--w-delta", type=float, default=0.5, help="Conditional delta (v - v_uncond) weight protecting counting/color/placement")
    p5.add_argument("--w-hidden", type=float, default=0.5)
    p5.add_argument("--eval-every", type=int, default=250)
    p5.add_argument("--auto-anchor-size", type=int, default=2048)
    p5.add_argument("--extract-batch", type=int, default=16)
    p5.add_argument("--seed", type=int, default=202608)
    p5.add_argument("--cache-device", choices=["auto", "cpu", "cuda"], default="auto")
    p5.set_defaults(func=cmd_prune_dit)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_cuda_accel(enable_tf32=not args.no_tf32)
    print("SEFT_COMB_RUNTIME:", _runtime_info(), flush=True)
    args.func(args)


if __name__ == "__main__":
    main()
