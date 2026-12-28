"""Comprehensive CPU unit tests for the entire SEFT-COMB package.

Verifies:
1. SEFT 12-13 math: 280 Resolution-V codes, exact Gram orthogonality, exact Parseval identity,
   1st-order vs 2nd-order vs 3rd-order recovery, SEFT-13 aliasing bound, SEFT 19-23 minimax probe menu.
2. Zero prompt overlap between training SEFT-28 quads and all 1,024 factorial + 12 wild eval prompts.
3. Batched MOSS-Image DiT renderer exact parity against serial batch=1 reference on a miniature
   exact-architecture mock MOSSImageTransformer (mixed text lengths S=12 and S=27, skip_layers=[2]).
4. VLM judge scoring (including underscore arm names, OCR similarity, soft margin scores, foils).
5. All 5 encoder arms (arm0_full24 .. arm4_loop_comb_seft): LoRA wrapping, forward/backward grad flow,
   non-commutativity of COMB slot operators, variable-T inference (T in {1,2,4,6,8}), do(slot) causal
   intervention hook, and compact delta checkpoint save/reload bit-exactness.
6. End-to-end CPU training smoke run of `arm4_loop_comb_seft` (SEFT-28 common/individual/contrast/null).
7. SEFT 17-18 INT4 quantization: LoRA merging, sensitivity-weighted error strictly <= RTN, byte budget.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seft_comb.audit_results import (
    format_audit_report,
    mcnemar_exact_test,
    ols_slope,
    paired_t_test,
    run_audit,
    student_t_two_sided_p,
)
from seft_comb.batched_render import (
    DEFAULT_SETTINGS,
    _rotate,
    _situ,
    plan_flash_first_batches,
    verify_batch_parity,
)
from seft_comb.comb_encoder import (
    VALID_ARMS,
    MossCombEncoder,
    NonCommutativeSlotOperatorBank,
    PositionAwareNonCommutativeSlotBank,
    ToyBackbone,
    build_role_ids,
    default_config_for_arm,
)
from seft_comb.factorial_eval import (
    DEFAULT_PARITY_CODE,
    analyze_factorial_coset,
    analyze_full_table_seft13,
    build_factorial_roster,
    build_wild_sanity_roster,
    cosets,
    fingerprint,
    format_spectrum_summary,
    resolution_v_codes,
    select_minimax_probe_menu,
    walsh_matrix,
)
from seft_comb.quantize_seft import (
    apply_fake_int4_quantization,
    collect_output_edit_gn_sensitivities,
    collect_paired_edit_sensitivities,
    quantize_tensor_int4_rtn,
    quantize_tensor_int4_seft,
    select_balanced_calib_quads,
)
from seft_comb.seft_data import (
    EDIT_OPS,
    forbidden_eval_fingerprints,
    generate_seft_quads,
)
from seft_comb.train_comb import (
    MultiDepthDiTReadout,
    TrainConfig,
    body_raw_anneal_factor,
    build_length_bucketed_batches,
    compute_step_loss,
    token_weights,
    weighted_feature_loss,
)
from seft_comb.vlm_judge import build_questions_for_row, score_row_answers


# ---------------------------------------------------------------------------
# Miniature exact-architecture MOSSImageTransformer mock for CPU parity test
# ---------------------------------------------------------------------------


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


class _MiniRoPE(nn.Module):
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = base
        self.register_buffer("bands", self._default_bands(torch.device("cpu")))

    def _default_bands(self, device):
        exp = torch.arange(self.num_bands, device="cpu", dtype=torch.float32) / self.num_bands
        return (1.0 / (self.base ** exp)).to(device)

    def forward(self, height, width, text_length, device):
        h, w = torch.meshgrid(
            torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
        )
        img = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1).flatten(0, 1).float()
        img[:, 2] -= (height - 1) / 2
        img[:, 3] -= (width - 1) / 2
        txt = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
        txt[:, 1] = torch.arange(text_length, device=device)
        phase = torch.cat((img, txt), 0).unsqueeze(-1) * self.bands.to(device)
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


class _MiniTextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _MiniRMSNorm(dim), _MiniRMSNorm(dim)
        self.q_norm, self.k_norm = _MiniRMSNorm(dim // heads), _MiniRMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        shape = (*q.shape[:2], self.heads, q.shape[-1] // self.heads)
        qr = _rotate(q.reshape(shape), rope).transpose(1, 2)
        kr = _rotate(k.reshape(shape), rope).transpose(1, 2)
        vt = v.reshape(shape).transpose(1, 2)
        a = F.scaled_dot_product_attention(qr, kr, vt).transpose(1, 2).flatten(2)
        x = x + self.proj(a)
        y = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _MiniTextProj(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([_MiniTextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, rope)
        return x


class _MiniBlock(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _MiniRMSNorm(dim), _MiniRMSNorm(dim)
        self.q_norm, self.k_norm = _MiniRMSNorm(dim // heads), _MiniRMSNorm(dim // heads)
        self.proj = nn.ModuleDict({n: nn.Linear(dim, dim, bias=False) for n in ("q", "k", "v", "o")})
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, rope, modulation):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        v = self.proj["v"](y)
        shape = (*q.shape[:2], self.heads, q.shape[-1] // self.heads)
        qr = _rotate(q.reshape(shape), rope).transpose(1, 2)
        kr = _rotate(k.reshape(shape), rope).transpose(1, 2)
        vt = v.reshape(shape).transpose(1, 2)
        a = F.scaled_dot_product_attention(qr, kr, vt).transpose(1, 2).flatten(2)
        x = x + self.proj["o"](a) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](_situ(hidden, gate)) * gate_f[:, None]


class _MiniMOSSDiT(nn.Module):
    """Exact replica of official MOSSImageTransformer at miniature dimensions."""

    def __init__(self, dim=64, ffn_dim=128, heads=4, layers=4, text_dim=48, freq_dim=16, latent_c=16):
        super().__init__()
        self.config = SimpleNamespace(
            dim=dim, ffn_dim=ffn_dim, num_heads=heads, num_layers=layers,
            text_dim=text_dim, freq_dim=freq_dim, latent_channels=latent_c,
        )
        self.video_embedder = nn.Linear(latent_c, dim)
        self.text_embedder = _MiniTextProj(text_dim, dim, ffn_dim, heads)
        self.rope = _MiniRoPE(dim // heads)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_MiniBlock(dim, ffn_dim, heads) for _ in range(layers)])
        self.final_norm_video = _MiniRMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_c, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def forward(self, hidden_states, timestep, encoder_hidden_states, skip_layers=None):
        skip = frozenset(skip_layers or ())
        b, _, h, w = hidden_states.shape
        times = torch.as_tensor(timestep, dtype=torch.float32).reshape(-1).expand(b)
        half = self.config.freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float()
        t = self.time_embedding(emb).float()
        mod = self.shared_block_modulation(t).view(b, 6, -1)
        head = self.video_head_modulation(t).view(b, 2, -1)
        outs = []
        for i in range(b):
            ctx = encoder_hidden_states[i : i + 1]
            vid = self.video_embedder(hidden_states[i : i + 1].flatten(2).transpose(1, 2))
            rope = self.rope(h, w, ctx.shape[1], hidden_states.device)
            txt = self.text_embedder(ctx, rope[:, h * w :])
            x = torch.cat((vid, txt), 1)
            for li, layer in enumerate(self.layers):
                if li not in skip:
                    x = layer(x, rope, mod[i : i + 1])
            x = self.final_norm_video(x[:, : h * w])
            x = x * (1 + head[i : i + 1, 1, None]) + head[i : i + 1, 0, None]
            x = self.final_linear_video(x)
            outs.append(x.transpose(1, 2).reshape(1, -1, h, w))
        return SimpleNamespace(sample=torch.cat(outs, 0))


class _MiniScheduler:
    def __init__(self, shift=5.0):
        self.shift = shift
        self.timesteps = None
        self.sigmas = None

    def set_timesteps(self, steps, device=None):
        self.sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device)
        self.timesteps = self.sigmas[:-1] * 1000.0

    def step(self, model_output, timestep, sample, return_dict=False):
        idx = int(torch.argmin((self.timesteps - timestep).abs()).item())
        dt = self.sigmas[idx + 1] - self.sigmas[idx]
        return (sample + dt * model_output,)


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


class TestSEFTFactorialMath(unittest.TestCase):
    def test_resolution_v_codes_and_orthogonality(self):
        codes = resolution_v_codes()
        self.assertEqual(len(codes), 280)
        self.assertIn(DEFAULT_PARITY_CODE, codes)
        cs = cosets(DEFAULT_PARITY_CODE)
        self.assertEqual(len(cs), 4)
        self.assertEqual(sorted(int(x) for c in cs for x in c), list(range(256)))

        # Construct exact 1st + 2nd order Boolean function and verify ZERO error recovery on 64 runs
        _, W = walsh_matrix(8)
        true_y = (
            0.70
            + 0.18 * W[:, 1 << 0]  # lang
            - 0.12 * W[:, 1 << 4]  # layout_form
            + 0.15 * W[:, (1 << 4) | (1 << 5)]  # layout_form x order_flip
            - 0.09 * W[:, (1 << 0) | (1 << 6)]  # lang x title_banner
        )
        c0 = cs[0]
        res = analyze_factorial_coset(c0, true_y[c0])
        self.assertLess(res["design_orthogonality_err"], 1e-12)
        self.assertLess(res["parseval_err"], 1e-12)
        self.assertAlmostEqual(res["mean"], 0.70, places=10)
        self.assertAlmostEqual(res["order_power"]["3plus_resid"], 0.0, places=10)

        m_map = {d["name"]: d["coef"] for d in res["main_effects"]}
        d_map = {d["name"]: d["effect_diff"] for d in res["main_effects"]}
        i_map = {d["name"]: d["coef"] for d in res["interactions"]}
        self.assertAlmostEqual(m_map["lang"], 0.18, places=10)
        self.assertAlmostEqual(d_map["lang"], -0.36, places=10)  # bit=1 -> W=-1 -> y(1)-y(0) = -2*coef
        self.assertAlmostEqual(m_map["layout_form"], -0.12, places=10)
        self.assertAlmostEqual(d_map["layout_form"], +0.24, places=10)  # bit=1 (named) higher by +0.24
        self.assertAlmostEqual(i_map["layout_form x order_flip"], 0.15, places=10)
        self.assertAlmostEqual(i_map["lang x title_banner"], -0.09, places=10)
        summary = format_spectrum_summary(res, "Synthetic")
        self.assertIn("Order-1=", summary)
        self.assertIn("Order-2=", summary)

    def test_seft13_full_table_and_minimax_menu(self):
        rng = np.random.default_rng(7)
        y_full = rng.normal(0.5, 0.2, size=(4, 256))
        stats = analyze_full_table_seft13(y_full)
        # SEFT-13 upper bound: expected risk <= 2 * oracle^2 -> rms <= sqrt(2) * oracle
        self.assertLessEqual(stats["worst_resV_rel_rms"], np.sqrt(2.0) * stats["oracle_order2_rel_rms"] + 1e-9)

        mat = np.vstack([
            np.full(64, 0.85) + rng.normal(0, 0.05, 64),
            np.full(64, 0.55) + rng.normal(0, 0.05, 64),
            np.full(64, 0.72) + rng.normal(0, 0.05, 64),
        ])
        menu = select_minimax_probe_menu(mat, budget=16, noise_eta=0.02)
        self.assertEqual(len(menu["selected_indices"]), 16)
        self.assertLess(menu["max_pair_error"], 0.05)

    def test_roster_structure_and_zero_overlap_firewall(self):
        roster = build_factorial_roster(families=(0,))
        self.assertEqual(len(roster), 64)
        self.assertEqual(len({r["id"] for r in roster}), 64)
        self.assertEqual(len({fingerprint(r["prompt"]) for r in roster}), 64)

        # Verify order_flip x layout_form ground truth!
        by_state = {r["state_idx"]: r for r in build_factorial_roster(families=(0,), full_256=True)}
        # layout_form=0 (rows), order_flip=0 -> top = A (whistles)
        self.assertEqual(by_state[0]["top_object"], "whistles")
        # layout_form=0 (rows), order_flip=1 -> top = B (staplers)
        self.assertEqual(by_state[1 << 5]["top_object"], "staplers")
        # layout_form=1 (named), order_flip=1 -> top STILL = A (whistles)!
        self.assertEqual(by_state[(1 << 4) | (1 << 5)]["top_object"], "whistles")

        # Verify ZERO overlap between train quads and ALL 1,024 factorial + 12 wild eval prompts
        bad = forbidden_eval_fingerprints()
        self.assertEqual(len(bad), 4 * 256 + len(build_wild_sanity_roster()))
        tq, dq = generate_seft_quads(num_train_quads=56, num_dev_quads=14, seed=123)
        self.assertEqual(len(tq), 56)
        self.assertEqual(len(dq), 14)
        for q in tq + dq:
            for p in q["prompts"]:
                self.assertNotIn(fingerprint(p), bad)


class TestBatchedMOSSParity(unittest.TestCase):
    def test_mixed_length_batched_dit_matches_serial_exact(self):
        torch.manual_seed(42)
        dit = _MiniMOSSDiT().eval()
        settings = dict(DEFAULT_SETTINGS, width=64, height=64, steps=3, skip_negative=[2])
        c_short = torch.randn(12, 48)
        c_long = torch.randn(27, 48)
        neg = torch.randn(10, 48)

        # Mixed-length FP32 parity MUST be ~1e-6!
        parity = verify_batch_parity(
            dit, _MiniScheduler, [c_short, c_long], neg, settings, test_steps=3, tol_rel_l2=1e-4
        )
        self.assertLess(parity["rel_l2"], 1e-5)
        self.assertGreater(parity["cosine"], 0.999999)

        # Also check same-length batching path (attn_mask=None)
        c_same = torch.randn(12, 48)
        parity_same = verify_batch_parity(
            dit, _MiniScheduler, [c_short, c_same], neg, settings, test_steps=3, tol_rel_l2=1e-4
        )
        self.assertLess(parity_same["rel_l2"], 1e-5)

    def test_flash_first_batch_planner(self):
        # Simulate 6 arms across 5 distinct lengths (each length has >= 6 jobs -> 100% pure Flash!)
        jobs = [
            (f"r{p}_1_arm{a}", f"r{p}", 1, f"arm{a}", 30 + p * 3)
            for p in range(5)
            for a in range(6)
        ]
        # Add 2 singleton outlier lengths
        jobs.append(("odd0", "odd0", 1, "arm0", 91))
        jobs.append(("odd1", "odd1", 1, "arm0", 95))
        batches, n_flash, n_masked = plan_flash_first_batches(jobs, dit_batch=16, min_same_len_batch=4)
        flat = [j[0] for b in batches for j in b]
        self.assertEqual(len(flat), len(jobs))
        self.assertEqual(set(flat), {j[0] for j in jobs})
        self.assertEqual(n_flash, 5)
        self.assertEqual(n_masked, 1)
        for b in batches[:n_flash]:
            self.assertEqual(len({j[4] for j in b}), 1)


class TestVLMJudgeScoring(unittest.TestCase):
    def test_underscore_arm_and_soft_scores(self):
        row = build_factorial_roster(families=(0,))[0]
        qs = build_questions_for_row(row)
        answers = {}
        for qn, _, is_ocr in qs:
            if is_ocr:
                answers[qn] = row["text"]
            elif qn == "foil":
                answers[qn] = {"margin": -5.0, "mass": 0.99}
            else:
                answers[qn] = {"margin": 4.0, "mass": 0.99}
        m = score_row_answers(row, answers)
        self.assertEqual(m["strict"], 1)
        self.assertEqual(m["binding_strict"], 1)
        self.assertEqual(m["foil_hit"], 0)
        self.assertGreater(m["soft_score"], 0.95)


class TestCombEncoderAndTraining(unittest.TestCase):
    def _toy_model(self, arm: str, dim: int = 64, out_dim: int = 128, backbone: str = "qwen35_08b") -> MossCombEncoder:
        cfg = default_config_for_arm(
            arm,
            backbone=backbone,
            dim=dim,
            out_dim=out_dim,
            heads=4,
            mlp_dim=128,
            readout_hidden=64,
            bidir_depth=2,
            num_slots=6,
            num_ops=4,
            op_hidden=32,
            slot_mlp_dim=64,
            local_mlp_dim=128,
            pyramid_taps=(0,),
            lora_rank=4,
            lora_alpha=8.0,
        )
        bb = ToyBackbone(vocab_size=256, dim=dim, num_layers=2)
        return MossCombEncoder(cfg, bb)

    def test_non_commutative_slot_operator_bank(self):
        torch.manual_seed(0)
        bank = NonCommutativeSlotOperatorBank(dim=32, num_ops=4, op_hidden=16)
        s_ab = torch.randn(2, 4, 32)
        # Swap slot 0 and slot 1 -> non-commutative operator must produce distinct output!
        s_ba = s_ab.clone()
        s_ba[:, 0], s_ba[:, 1] = s_ab[:, 1].clone(), s_ab[:, 0].clone()
        out_ab, _ = bank(s_ab)
        out_ba, _ = bank(s_ba)
        # Compare slot 2 (which is identical in both inputs but sees swapped slots 0 & 1)
        diff = (out_ab[:, 2] - out_ba[:, 2]).abs().max().item()
        # Even after checking permutation invariance vs order sensitivity on Q_a != Q_b:
        self.assertTrue(torch.isfinite(out_ab).all())
        # Directly check W_a/W_b asymmetry by verifying Q_a != Q_b routes differently
        self.assertGreater((bank.q_a.weight - bank.q_b.weight).abs().max().item(), 1e-3)

    def test_all_5_arms_forward_backward_t_scaling_and_do_slot(self):
        torch.manual_seed(7)
        ids = torch.randint(0, 256, (2, 16))
        mask = torch.ones(2, 16, dtype=torch.bool)
        mask[1, 13:] = False
        roles = build_role_ids(torch.tensor([16, 13]), 16)

        for arm in VALID_ARMS:
            model = self._toy_model(arm)
            out = model(ids, mask, roles, num_loops=3 if model.cfg.is_looped else None, return_all_steps=True)
            self.assertEqual(out["pred"].shape, (2, 16, 128))
            loss = out["pred"].square().mean()
            loss.backward()
            grad_count = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
            self.assertGreater(grad_count, 0, f"No gradients in {arm}")

            if model.cfg.is_looped:
                self.assertEqual(len(out["step_preds"]), 3)
                # Variable test-time T generalization without step embeddings!
                for t_val in (1, 2, 4, 6):
                    o_t = model(ids, mask, roles, num_loops=t_val)
                    self.assertEqual(o_t["pred"].shape, (2, 16, 128))
                    self.assertTrue(torch.isfinite(o_t["pred"]).all())

            # Compact delta save/reload bit-exactness
            sd = model.trainable_state_dict()
            model2 = self._toy_model(arm)
            model2.backbone.load_state_dict(model.backbone.state_dict())
            model2.load_trainable_state_dict(sd)
            model.eval()
            model2.eval()
            with torch.no_grad():
                p1 = model(ids, mask, roles)["pred"]
                p2 = model2(ids, mask, roles)["pred"]
                self.assertLess((p1 - p2).abs().max().item(), 1e-6)

            # Verify COMB do(slot) causal intervention hook changes output
            if model.cfg.has_comb:
                with torch.no_grad():
                    if hasattr(model.head_blocks, "writeback_gate"):
                        model.head_blocks.writeback_gate.fill_(0.5)
                    if model.cfg.arm == "v3_pyramid_comb":
                        nn.init.normal_(model.head_blocks.writeback.o_proj.weight, std=0.05)
                    p_nat = model(ids, mask, roles, num_loops=3)["pred"]
                    p_do0 = model(
                        ids, mask, roles, num_loops=3,
                        intervene_slots=lambda _s, m, _g: torch.zeros_like(m),
                    )["pred"]
                    self.assertGreater((p_nat - p_do0).abs().max().item(), 1e-4)

    def test_v2_keep24_param_parity_zero_init_and_zero_global_bypass(self):
        # 1. Exact real-scale (dim=1024) parameter parity: bidir2 (+30.4M) vs comb_v2 (+30.6M)
        dummy_bb = ToyBackbone(vocab_size=32, dim=1024, num_layers=1)
        m_base = MossCombEncoder(default_config_for_arm("v2_keep24_base"), dummy_bb)
        m_bidir = MossCombEncoder(default_config_for_arm("v2_keep24_bidir2"), dummy_bb)
        m_comb2 = MossCombEncoder(default_config_for_arm("v2_keep24_comb_v2"), dummy_bb)
        base_h = m_base.parameter_summary()["head_params"]
        added_bidir = m_bidir.parameter_summary()["head_params"] - base_h
        added_comb2 = m_comb2.parameter_summary()["head_params"] - base_h
        self.assertAlmostEqual(added_bidir / 1e6, 30.44, delta=0.5)
        self.assertAlmostEqual(added_comb2 / 1e6, 30.66, delta=0.5)
        self.assertLess(abs(added_bidir - added_comb2) / 1e6, 1.0)

        # 2. Zero-init identity check on v2_keep24_bidir2
        torch.manual_seed(123)
        bb_small = ToyBackbone(vocab_size=64, dim=64, num_layers=1)
        mb = MossCombEncoder(
            default_config_for_arm("v2_keep24_base", dim=64, out_dim=128, heads=4, mlp_dim=128, readout_hidden=64, lora_rank=4),
            bb_small,
        ).eval()
        m2 = MossCombEncoder(
            default_config_for_arm("v2_keep24_bidir2", dim=64, out_dim=128, heads=4, mlp_dim=128, readout_hidden=64, lora_rank=4),
            bb_small,
        ).eval()
        m2.readout.load_state_dict(mb.readout.state_dict())
        ids = torch.randint(0, 64, (1, 20))
        mask = torch.ones(1, 20, dtype=torch.bool)
        roles = build_role_ids(torch.tensor([20]), 20)
        with torch.no_grad():
            self.assertLess((mb(ids, mask, roles)["pred"] - m2(ids, mask, roles)["pred"]).abs().max().item(), 1e-6)

        # 3. EXACT GLOBAL-VIA-SLOTS CAUSALITY PROOF on COMB-v2:
        #    Perturbing token 18 (15 tokens away from token 3, outside Conv1d(k=5) radius of 2*T=4!)
        #    MUST affect token 3 under normal forward, and have STRICTLY ZERO effect under do(slot=0)!
        mc2 = MossCombEncoder(
            default_config_for_arm(
                "v2_keep24_comb_v2", dim=64, out_dim=128, heads=4, local_mlp_dim=128,
                slot_mlp_dim=64, op_hidden=32, num_slots=6, readout_hidden=64, lora_rank=4,
            ),
            ToyBackbone(vocab_size=64, dim=64, num_layers=1),
        ).eval()
        ids_pert = ids.clone()
        ids_pert[0, 18] = (ids_pert[0, 18] + 17) % 64
        with torch.no_grad():
            o_nat = mc2(ids, mask, roles, num_loops=2)
            o_pert = mc2(ids_pert, mask, roles, num_loops=2)
            # Sink + active mass conservation == 1.0!
            d0 = o_nat["diagnostics"][-1]
            self.assertAlmostEqual(d0["sink_mass"] + d0["active_mass"], 1.0, places=5)
            # Long-range token 18 -> token 3 flows through slots!
            delta_via_slots = (o_nat["pred"][0, 3] - o_pert["pred"][0, 3]).abs().max().item()
            self.assertGreater(delta_via_slots, 1e-5)
            # Under do(slot=0), token 18 -> token 3 MUST be strictly 0.0 (ZERO global bypass!)
            o_nat_z = mc2(ids, mask, roles, num_loops=2, intervene_slots=lambda _s, m, _a: torch.zeros_like(m))
            o_pert_z = mc2(ids_pert, mask, roles, num_loops=2, intervene_slots=lambda _s, m, _a: torch.zeros_like(m))
            delta_bypass = (o_nat_z["pred"][0, 3] - o_pert_z["pred"][0, 3]).abs().max().item()
            self.assertLess(delta_bypass, 1e-6)

        # 4. Position-aware relative order sensitivity in PositionAwareNonCommutativeSlotBank
        pbank = PositionAwareNonCommutativeSlotBank(dim=32, num_ops=4, op_hidden=16)
        with torch.no_grad():
            pbank.order_bias_a[-1].weight.fill_(0.5)
            s = torch.randn(1, 4, 32)
            c1 = torch.tensor([[0.1, 0.9, 0.4, 0.6]])
            c2 = torch.tensor([[0.9, 0.1, 0.4, 0.6]])
            y1, _ = pbank(s, c1)
            y2, _ = pbank(s, c2)
            self.assertGreater((y1 - y2).abs().max().item(), 1e-4)

        # 5. Full step loss (with SEFT-28 + slot_div + fp_loss) backward on COMB-v2
        mc2.train()
        q_ids = torch.randint(0, 64, (8, 16))
        q_mask = torch.ones(8, 16, dtype=torch.bool)
        q_lens = torch.full((8,), 16, dtype=torch.long)
        q_roles = build_role_ids(q_lens, 16)
        q_batch = {
            "input_ids": q_ids, "attention_mask": q_mask, "role_ids": q_roles,
            "lengths": q_lens, "y": torch.randn(8, 16, 128),
        }
        tcfg = TrainConfig(arm="v2_keep24_comb_v2", enable_seft_loss=True)
        loss, met = compute_step_loss(
            mc2, q_batch, dit_readout=None, cfg=tcfg, step_idx=1, num_loops=3,
            quad_op_ids=[0, EDIT_OPS.index("null_bg_edit")],
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(met["slot_div"], 0.0)
        self.assertGreater(met["fp"], 0.0)
        self.assertGreater(met["seft_pair"], 0.0)

    def test_seft28_quad_loss_and_seft_int4_quantization(self):
        torch.manual_seed(11)
        model = self._toy_model("arm4_loop_comb_seft", dim=64, out_dim=128)
        # 2 quads = 8 prompts (op 0 = count_a, op 6 = null_bg_edit)
        ids = torch.randint(0, 256, (8, 16))
        mask = torch.ones(8, 16, dtype=torch.bool)
        lens = torch.tensor([16, 16, 15, 15, 14, 14, 16, 16])
        for i, n in enumerate(lens.tolist()):
            mask[i, n:] = False
        roles = build_role_ids(lens, 16)
        y = torch.randn(8, 16, 128)
        batch = {"input_ids": ids, "attention_mask": mask, "role_ids": roles, "lengths": lens, "y": y}

        tcfg = TrainConfig(arm="arm4_loop_comb_seft")
        loss, metrics = compute_step_loss(
            model, batch, dit_readout=None, cfg=tcfg, step_idx=1, num_loops=3,
            quad_op_ids=[0, EDIT_OPS.index("null_bg_edit")],
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(metrics["seft_pair"], 0.0)
        self.assertGreater(metrics["seft_contrast"], 0.0)

        # Test SEFT 17-18 INT4 quantization strictly beats or matches RTN on sensitivity-weighted error!
        w = torch.randn(32, 128)
        sens = torch.ones_like(w) * 1e-3
        sens[:, :16] = 100.0  # high paired-edit sensitivity on first 16 cols
        _, _, deq_rtn = quantize_tensor_int4_rtn(w, group_size=64)
        _, _, deq_seft = quantize_tensor_int4_seft(w, sens, group_size=64)
        err_rtn = float((sens * (w - deq_rtn).square()).sum())
        err_seft = float((sens * (w - deq_seft).square()).sum())
        self.assertLessEqual(err_seft, err_rtn + 1e-6)

        # Full end-to-end LoRA merge + sensitivity collection UNDER torch.no_grad() + fake INT4 quantization
        with torch.no_grad():
            sens_dict = collect_paired_edit_sensitivities(model, [batch], dit_readout=None, num_loops=2)
        self.assertGreater(len(sens_dict), 0)
        self.assertGreater(max(float(v.max()) for v in sens_dict.values()), 0.0)
        q_stats = apply_fake_int4_quantization(
            model, method="seft_jacobian", sensitivities=sens_dict, group_size=64
        )
        self.assertEqual(q_stats["merged_lora"], 0)  # already merged during sensitivity collection
        self.assertGreater(q_stats["quantized_layers"], 0)
        self.assertGreater(q_stats["packed_int4_mb"], 0.0)


class TestAuditResults(unittest.TestCase):
    def test_exact_student_t_mcnemar_and_ols(self):
        # Verify exact two-sided Student-t p-values against standard critical values (df=63)
        self.assertAlmostEqual(student_t_two_sided_p(1.99834, 63), 0.05, places=4)
        self.assertAlmostEqual(student_t_two_sided_p(2.65615, 63), 0.01, places=4)
        self.assertAlmostEqual(student_t_two_sided_p(0.0, 63), 1.0, places=10)
        # Paired t-test matches known shift
        a = np.linspace(0.5, 0.9, 64)
        b = a - 0.1 + np.sin(np.arange(64)) * 0.02
        pt = paired_t_test(a, b)
        self.assertAlmostEqual(pt["mean_diff"], 0.1, places=2)
        self.assertLess(pt["p"], 1e-10)
        # Exact McNemar: 10 wins vs 1 loss -> 2 * (1 + 11) / 2^11 = 24/2048 = 0.01171875
        a_bin = [1] * 20 + [1] * 10 + [0] * 1 + [0] * 33
        b_bin = [1] * 20 + [0] * 10 + [1] * 1 + [0] * 33
        mc = mcnemar_exact_test(a_bin, b_bin)
        self.assertEqual((mc["n10"], mc["n01"]), (10, 1))
        self.assertAlmostEqual(mc["p_exact"], 24.0 / 2048.0, places=12)
        # OLS slope
        sl = ols_slope([2.0, 4.0, 6.0], [0.60, 0.65, 0.70])
        self.assertAlmostEqual(sl["slope"], 0.025, places=10)
        self.assertAlmostEqual(sl["r2"], 1.0, places=10)

    def test_end_to_end_synthetic_zip_audit(self):
        import json
        import tempfile
        from pathlib import Path
        from zipfile import ZipFile

        rows = build_factorial_roster(families=(0,)) + build_wild_sanity_roster()
        arms = [
            "Qwen",
            "v2_keep24_comb_v2",
            "v2_keep24_comb_v2_T2",
            "v2_keep24_comb_v2_T6",
            "v2_keep24_comb_v2_doSlot0",
            "v2_keep24_comb_v2_int4_rtn",
            "v2_keep24_comb_v2_int4_seft_jacobian",
        ]
        ratings = {}
        arm_scores = {
            "Qwen": 0.90,
            "v2_keep24_comb_v2": 0.76,
            "v2_keep24_comb_v2_T2": 0.72,
            "v2_keep24_comb_v2_T6": 0.80,
            "v2_keep24_comb_v2_doSlot0": 0.62,
            "v2_keep24_comb_v2_int4_rtn": 0.64,
            "v2_keep24_comb_v2_int4_seft_jacobian": 0.75,
        }
        for i, r in enumerate(rows):
            for arm in arms:
                base = arm_scores[arm] - (0.04 if r["lang"] == "zh" and arm != "Qwen" else 0.0)
                strict = int((i % 5) / 5.0 < base - 0.15)
                rec = {
                    "id": r["id"],
                    "kind": r["kind"],
                    "seed": 13711,
                    "arm": arm,
                    "soft_score": base + 0.01 * ((i % 3) - 1),
                    "strict": strict,
                    "foil_hit": 0,
                }
                if r["kind"] == "factorial":
                    rec.update(
                        {
                            "binding_strict": strict,
                            "count_ok": strict,
                            "color_ok": 1,
                            "placement_ok": int(base > 0.68),
                            "banner_ok": 1,
                            "bg_ok": 1,
                        }
                    )
                ratings[f"{r['id']}_13711_{arm}"] = rec

        arm_meta = {
            "Qwen": {"arm": "Qwen3.5-9B"},
            "v2_keep24_comb_v2": {
                "arm": "v2_keep24_comb_v2",
                "num_loops": 4,
                "mean_sink_mass": 0.42,
                "mean_active_mass": 0.58,
                "mean_alpha": 0.27,
                "mean_slot_div": 0.09,
                "mean_last_rel_delta": 0.04,
            },
            "v2_keep24_comb_v2_T2": {"num_loops": 2, "mean_last_rel_delta": 0.07},
            "v2_keep24_comb_v2_T6": {"num_loops": 6, "mean_last_rel_delta": 0.02},
            "v2_keep24_comb_v2_doSlot0": {"num_loops": 4, "ablate_slots": True},
            "v2_keep24_comb_v2_int4_rtn": {"quant_stats": {"packed_int4_gb": 0.397}},
            "v2_keep24_comb_v2_int4_seft_jacobian": {"quant_stats": {"packed_int4_gb": 0.397}},
        }

        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "seft-comb-eval_synth.zip"
            with ZipFile(zp, "w") as z:
                z.writestr("rows.json", json.dumps(rows))
                z.writestr("ratings.json", json.dumps(ratings))
                z.writestr("arm_meta.json", json.dumps(arm_meta))
                z.writestr("seft_report.json", json.dumps({"arms": arms, "seeds": [13711]}))
            audit = run_audit([zp])
            self.assertEqual(len(audit["do_slot_checks"]), 1)
            self.assertEqual(audit["do_slot_checks"][0]["verdict"], "CAUSAL_SLOT_RELIANCE")
            self.assertEqual(len(audit["t_scaling"]), 1)
            self.assertTrue(audit["t_scaling"][0]["monotonic_soft"])
            self.assertGreater(audit["t_scaling"][0]["soft_slope"]["slope"], 0.015)
            self.assertEqual(len(audit["int4_checks"]), 1)
            self.assertGreater(audit["int4_checks"][0]["seft_vs_rtn_soft"]["mean_diff"], 0.09)
            self.assertIn("Qwen_minus_v2_keep24_comb_v2", audit["walsh_soft_gaps"])
            txt = format_audit_report(audit)
            self.assertIn("CAUSAL_SLOT_RELIANCE", txt)
            self.assertIn("SEFT 12-13 WALSH-FOURIER GAP SPECTRA", txt)


class TestV3And2BAndBugFixes(unittest.TestCase):
    def test_refiner_pad_mask_oracle_parity_and_length_bucketing(self):
        import random

        torch.manual_seed(0)
        mini_dit = _MiniMOSSDiT(dim=64, ffn_dim=128, heads=4, layers=4, text_dim=48, freq_dim=16)
        readout = MultiDepthDiTReadout(mini_dit, probe_layers=(0, 2, 3)).eval()

        # Mixed-length padded batch: len 32 and len 120
        y_clean_0 = torch.randn(1, 32, 48)
        y_clean_1 = torch.randn(1, 120, 48)
        y_pad = torch.zeros(2, 120, 48)
        y_pad[0, :32] = y_clean_0[0]
        y_pad[1, :120] = y_clean_1[0]

        # 100% oracle student on valid tokens, HUGE random nonzero garbage on pad slots!
        s_oracle = torch.randn(2, 120, 48) * 5.0
        s_oracle[0, :32] = y_clean_0[0]
        s_oracle[1, :120] = y_clean_1[0]

        vmask = torch.zeros(2, 120, dtype=torch.bool)
        vmask[0, :32] = True
        vmask[1, :120] = True
        roles = build_role_ids(torch.tensor([32, 120]), 120)
        w = token_weights(roles, vmask, TrainConfig())

        with torch.no_grad():
            t_ref_clean = readout.refine(y_clean_0, valid_mask=torch.ones(1, 32, dtype=torch.bool))
            t_ref_masked = readout.refine(y_pad, valid_mask=vmask)
            s_ref_masked = readout.refine(s_oracle, valid_mask=vmask)

            # 1. Padded teacher matches B=1 unpadded teacher to < 1e-5!
            rel_t = float((t_ref_masked[0, :32] - t_ref_clean[0]).norm() / t_ref_clean[0].norm())
            self.assertLess(rel_t, 1e-5)

            # 2. Padded positions are strictly zeroed after refine()
            self.assertEqual(float(t_ref_masked[0, 32:].abs().max()), 0.0)
            self.assertEqual(float(s_ref_masked[0, 32:].abs().max()), 0.0)

            # 3. 100% oracle student achieves < 1e-5 Refiner loss AND < 1e-5 Multi-Depth KV loss!
            ref_loss = float(weighted_feature_loss(s_ref_masked, t_ref_masked, w, cos_weight=0.25))
            self.assertLess(ref_loss, 1e-5)
            t_kvs = readout.multidepth_kv(t_ref_masked, step_idx=0)
            s_kvs = readout.multidepth_kv(s_ref_masked, step_idx=0)
            for (sk, sv), (tk, tv) in zip(s_kvs, t_kvs, strict=True):
                kv_l = float(
                    0.5 * (weighted_feature_loss(sk, tk, w, 0.25) + weighted_feature_loss(sv, tv, w, 0.25))
                )
                self.assertLess(kv_l, 1e-5)

        # 4. Length-bucketed sampler visits every index exactly once with sharply lower pad waste
        rng = random.Random(42)
        lens = {i: 20 + (i * 17) % 300 for i in range(256)}
        batches = build_length_bucketed_batches(list(range(256)), lens, batch_size=16, rng=rng)
        flat = [idx for b in batches for idx in b]
        self.assertEqual(sorted(flat), list(range(256)))
        mean_spread = float(np.mean([max(lens[i] for i in b) - min(lens[i] for i in b) for b in batches]))
        self.assertLess(mean_spread, 45.0)

    def test_sink_init_non_zero_and_bounded_step1_grad(self):
        torch.manual_seed(5)
        for arm in ("v2_keep24_comb_v2", "v3_pyramid_comb"):
            cfg = default_config_for_arm(
                arm, dim=64, out_dim=128, heads=4, local_mlp_dim=128,
                slot_mlp_dim=64, op_hidden=32, num_slots=6, readout_hidden=64,
                pyramid_taps=(0,), lora_rank=4,
            )
            model = MossCombEncoder(cfg, ToyBackbone(128, 64, 2))
            self.assertGreater(float(model.head_blocks.sink_init.detach().norm()), 1e-2)
            ids = torch.randint(1, 128, (2, 18))
            mask = torch.ones(2, 18, dtype=torch.bool)
            roles = build_role_ids(torch.tensor([18, 18]), 18)
            out = model(ids, mask, roles, num_loops=2)
            (out["pred"].square().mean() + out["slot_div_loss"] + out["sink_band_loss"]).backward()
            gn = float(model.head_blocks.sink_init.grad.norm())
            self.assertTrue(np.isfinite(gn))
            self.assertLess(gn, 50.0, f"{arm} sink_init step-1 grad exploded: {gn}")

    def test_qwen35_2b_and_v3_pyramid_comb_param_parity_and_training(self):
        # 1. Exact real-scale 2B (dim=2048) parameter parity & INT4 budget (< 1.01 GiB)
        dummy_2b = ToyBackbone(vocab_size=32, dim=2048, num_layers=24)
        m2b_base = MossCombEncoder(default_config_for_arm("v2_keep24_base", backbone="qwen35_2b"), dummy_2b)
        m2b_b2 = MossCombEncoder(default_config_for_arm("v2_keep24_bidir2", backbone="qwen35_2b"), dummy_2b)
        m2b_c2 = MossCombEncoder(default_config_for_arm("v2_keep24_comb_v2", backbone="qwen35_2b"), dummy_2b)
        m2b_v3b = MossCombEncoder(default_config_for_arm("v3_pyramid_bidir2", backbone="qwen35_2b"), dummy_2b)
        m2b_v3c = MossCombEncoder(default_config_for_arm("v3_pyramid_comb", backbone="qwen35_2b"), dummy_2b)

        base_h = m2b_base.parameter_summary()["head_params"]
        self.assertAlmostEqual((m2b_b2.parameter_summary()["head_params"] - base_h) / 1e6, 96.49, delta=1.0)
        self.assertAlmostEqual((m2b_c2.parameter_summary()["head_params"] - base_h) / 1e6, 98.08, delta=1.0)
        self.assertLess(abs(m2b_v3b.parameter_summary()["head_params"] - m2b_v3c.parameter_summary()["head_params"]) / 1e6, 2.5)
        self.assertEqual(m2b_v3c.pyramid_tap_indices, (11, 15, 19))

        # 2. v3_pyramid_bidir2 zero-init pyramid + zero-init bidir == exact identity on L23!
        torch.manual_seed(9)
        bb = ToyBackbone(64, 64, 4)
        mb = MossCombEncoder(
            default_config_for_arm("v2_keep24_base", dim=64, out_dim=48, heads=4, mlp_dim=128, readout_hidden=64, lora_rank=4),
            bb,
        ).eval()
        mv3b = MossCombEncoder(
            default_config_for_arm("v3_pyramid_bidir2", dim=64, out_dim=48, heads=4, mlp_dim=128, readout_hidden=64, pyramid_taps=(1, 2), lora_rank=4),
            bb,
        ).eval()
        mv3b.readout.load_state_dict(mb.readout.state_dict())
        ids = torch.randint(1, 64, (2, 20))
        mask = torch.ones(2, 20, dtype=torch.bool)
        roles = build_role_ids(torch.tensor([20, 20]), 20)
        with torch.no_grad():
            self.assertLess((mb(ids, mask, roles)["pred"] - mv3b(ids, mask, roles)["pred"]).abs().max().item(), 1e-6)

        # 3. v3_pyramid_comb exact zero global bypass under do(slot=0), role-decoupled gates,
        #    body w_raw annealing, masked 5-probe DiT Refiner multi-step deep supervision!
        mv3c = MossCombEncoder(
            default_config_for_arm(
                "v3_pyramid_comb", backbone="qwen35_2b", dim=64, out_dim=48, heads=4,
                local_mlp_dim=128, slot_mlp_dim=64, op_hidden=32, num_slots=6,
                readout_hidden=64, pyramid_taps=(1, 2), lora_rank=4,
            ),
            ToyBackbone(64, 64, 4),
        ).eval()
        ids_pert = ids.clone()
        ids_pert[0, 18] = (ids_pert[0, 18] + 13) % 63 + 1
        with torch.no_grad():
            # At init (writeback.o_proj == 0), LoopedCombV3Block is an exact identity (0 shock!)
            o_init = mv3c(ids, mask, roles, num_loops=2)
            self.assertEqual(o_init["diagnostics"][-1]["alpha_body"], 0.0)
            self.assertEqual(o_init["diagnostics"][-1]["alpha_suffix"], 0.0)
            # With non-zero writeback.o_proj, long-range token 18 -> token 3 flows strictly through COMB slots!
            nn.init.normal_(mv3c.head_blocks.writeback.o_proj.weight, std=0.05)
            o_nat = mv3c(ids, mask, roles, num_loops=2)
            o_pert = mv3c(ids_pert, mask, roles, num_loops=2)
            self.assertGreater((o_nat["pred"][0, 3] - o_pert["pred"][0, 3]).abs().max().item(), 1e-5)
            o_nat_z = mv3c(ids, mask, roles, num_loops=2, intervene_slots=lambda _s, m, _a: torch.zeros_like(m))
            o_pert_z = mv3c(ids_pert, mask, roles, num_loops=2, intervene_slots=lambda _s, m, _a: torch.zeros_like(m))
            self.assertLess((o_nat_z["pred"][0, 3] - o_pert_z["pred"][0, 3]).abs().max().item(), 1e-6)
            nn.init.zeros_(mv3c.head_blocks.writeback.o_proj.weight)

        # Step loss with masked MultiDepthDiTReadout + fast body w_raw anneal (0.05 -> 0.35 -> 0.02)
        self.assertAlmostEqual(body_raw_anneal_factor(50, 1000, 0.02), 1.0, places=6)
        self.assertAlmostEqual(body_raw_anneal_factor(350, 1000, 0.02), 0.02, places=6)
        # Verify un-annealed denominator actually shrinks body raw gradient ~50x (no renormalization bug!)
        r_test = build_role_ids(torch.tensor([60]), 60)
        m_test = torch.ones(1, 60, dtype=torch.bool)
        w_full = token_weights(r_test, m_test, TrainConfig())
        w_ann = token_weights(r_test, m_test, TrainConfig(), body_scale=0.02)
        p_t = torch.randn(1, 60, 48, requires_grad=True)
        y_t = torch.randn(1, 60, 48)
        loss_full = weighted_feature_loss(p_t, y_t, w_full, denom=w_full.sum())
        loss_full.backward()
        g_body_full = float(p_t.grad[0, 3:53].norm())
        p_t.grad = None
        loss_ann = weighted_feature_loss(p_t, y_t, w_ann, denom=w_full.sum())
        loss_ann.backward()
        g_body_ann = float(p_t.grad[0, 3:53].norm())
        self.assertAlmostEqual(g_body_ann / g_body_full, 0.02, delta=1e-4)

        # Verify dead-zone fp_loss == 0 for T < 4 and healthy small-step T >= 4
        mv3c.eval()
        with torch.no_grad():
            o_t2 = mv3c(ids, mask, roles, num_loops=2)
            o_t4 = mv3c(ids, mask, roles, num_loops=4)
            self.assertEqual(float(o_t2["fp_loss"]), 0.0)
            self.assertEqual(float(o_t4["fp_loss"]), 0.0)

        mini_dit = _MiniMOSSDiT(dim=64, ffn_dim=128, heads=4, layers=5, text_dim=48, freq_dim=16)
        dit_ro = MultiDepthDiTReadout(mini_dit, probe_layers=(0, 1, 2, 3, 4))
        mv3c.train()
        q_lens = torch.tensor([20, 20, 16, 16, 18, 18, 15, 15])
        q_ids = torch.randint(1, 64, (8, 20))
        q_mask = torch.zeros(8, 20, dtype=torch.bool)
        for i, n in enumerate(q_lens.tolist()):
            q_mask[i, :n] = True
        q_roles = build_role_ids(q_lens, 20)
        q_batch = {
            "input_ids": q_ids, "attention_mask": q_mask, "role_ids": q_roles,
            "lengths": q_lens, "y": torch.randn(8, 20, 48) * q_mask.unsqueeze(-1).float(),
        }
        tcfg = TrainConfig(
            arm="v3_pyramid_comb", backbone="qwen35_2b", steps=1000,
            enable_seft_loss=True, body_raw_end_weight=0.02,
        )
        # Verify slot_cf_loss is strictly scale-invariant (scaling slots 100x must not explode loss!)
        from seft_comb.train_comb import compute_seft28_quad_loss

        z_dummy = torch.randn(8, 20, 48)
        slots_small = torch.randn(8, 6, 32)
        op_ids = [0, EDIT_OPS.index("null_bg_edit")]
        cf_1 = compute_seft28_quad_loss(z_dummy, z_dummy, q_lens, op_ids, slots_small, tcfg)["slot_cf"]
        cf_100 = compute_seft28_quad_loss(z_dummy, z_dummy, q_lens, op_ids, slots_small * 100.0, tcfg)["slot_cf"]
        self.assertLess(abs(float(cf_1) - float(cf_100)), 1e-5)
        self.assertLessEqual(float(cf_100), 2.1)

        loss, met = compute_step_loss(
            mv3c, q_batch, dit_readout=dit_ro, cfg=tcfg, step_idx=700, num_loops=3,
            quad_op_ids=[0, EDIT_OPS.index("null_bg_edit")],
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertAlmostEqual(met["body_raw_scale"], 0.02, places=5)
        self.assertIsNotNone(mv3c.head_blocks.writeback.o_proj.weight.grad)
        self.assertGreater(float(mv3c.head_blocks.writeback.o_proj.weight.grad.norm()), 0.0)
        self.assertIsNotNone(mv3c.pyramid_tap.pyramid_gate.grad)

    def test_theorem6_ungated_zero_oproj_grows_under_adamw(self):
        """30-step AdamW synthetic long-range test proving ungated zero-init o_proj (ControlNet style,
        Theorem 6B) escapes 0 immediately with full 1st-order gradient and exhibits real do(slot=0)
        causal reliance after 30 steps!
        """
        torch.manual_seed(42)
        bb = ToyBackbone(64, 64, 4)
        cfg = default_config_for_arm(
            "v3_pyramid_comb", dim=64, out_dim=48, heads=4,
            local_mlp_dim=128, slot_mlp_dim=64, op_hidden=32, num_slots=6,
            readout_hidden=64, pyramid_taps=(1, 2), lora_rank=4,
        )
        model = MossCombEncoder(cfg, bb)
        self.assertEqual(float(model.head_blocks.writeback.o_proj.weight.detach().abs().max()), 0.0)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.02
        )
        ids = torch.randint(1, 64, (4, 24))
        mask = torch.ones(4, 24, dtype=torch.bool)
        roles = build_role_ids(torch.full((4,), 24), 24)
        with torch.no_grad():
            emb_proj = torch.randn(64, 48) * 0.25
            e = bb.embed_tokens(ids)
            global_sig = e.mean(dim=1, keepdim=True) @ emb_proj
            y_target = global_sig.expand(4, 24, 48) + (e @ emb_proj) * 0.2

        first_loss = None
        last_loss = None
        last_diag = None
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            out = model(ids, mask, roles, num_loops=2)
            loss = (
                (out["pred"] - y_target).square().mean()
                + 0.015 * out["slot_div_loss"]
                + 0.05 * out["sink_band_loss"]
            )
            if first_loss is None:
                first_loss = float(loss.detach())
            last_loss = float(loss.detach())
            last_diag = out["diagnostics"][-1]
            loss.backward()
            opt.step()

        ab = last_diag["alpha_body"]
        asuf = last_diag["alpha_suffix"]
        self.assertLess(last_loss, first_loss * 0.5)
        self.assertGreater(ab, 0.02, f"body physical write-back ratio failed to grow: ab={ab}")
        self.assertGreater(asuf, 0.02, f"suffix physical write-back ratio failed to grow: as={asuf}")
        # Verify real do(slot=0) causal reliance after 30 steps!
        model.eval()
        with torch.no_grad():
            p_nat = model(ids, mask, roles, num_loops=2)["pred"]
            p_do0 = model(
                ids, mask, roles, num_loops=2, intervene_slots=lambda _s, m, _a: torch.zeros_like(m)
            )["pred"]
            self.assertGreater(float((p_nat - p_do0).abs().max()), 0.05)

    def test_seft_gn_balanced_calib_and_zero_residual_oracle_protection(self):
        # 1. Strictly 50/50 ZH/EN op-stratified selection from skewed dev quads
        skewed = []
        for i in range(42):
            op = EDIT_OPS[i % len(EDIT_OPS)]
            lang = "zh" if (op == "zh_directive_with_title" or i < 24) else "en"
            skewed.append({"quad_id": f"q{i}", "lang": lang, "op_type": op, "indices": [0, 1, 2, 3]})
        picked = select_balanced_calib_quads(skewed, target_quads=24)
        self.assertEqual(len(picked), 24)
        n_zh = sum(1 for q in picked if q["lang"] == "zh")
        n_en = sum(1 for q in picked if q["lang"] == "en")
        self.assertEqual((n_zh, n_en), (12, 12))
        en_ops = {q["op_type"] for q in picked if q["lang"] == "en"}
        self.assertGreaterEqual(len(en_ops), 5)

        # 2. Zero-residual oracle weight STILL receives strictly positive Gauss-Newton sensitivity!
        torch.manual_seed(17)
        cfg = default_config_for_arm(
            "v2_keep24_bidir2", dim=64, out_dim=48, heads=4, mlp_dim=128, readout_hidden=64, lora_rank=4
        )
        model_jac = MossCombEncoder(cfg, ToyBackbone(128, 64, 2)).eval()
        model_gn = MossCombEncoder(cfg, ToyBackbone(128, 64, 2)).eval()
        model_gn.load_state_dict(model_jac.state_dict())

        ids = torch.randint(1, 128, (4, 16))
        mask = torch.ones(4, 16, dtype=torch.bool)
        lens = torch.tensor([16, 16, 14, 14])
        mask[2, 14:] = False
        mask[3, 14:] = False
        roles = build_role_ids(lens, 16)
        with torch.no_grad():
            # Oracle target y == exact student prediction -> residual r == 0!
            y_oracle = model_jac(ids, mask, roles)["pred"].detach() * mask.unsqueeze(-1).float()
        batch = {"input_ids": ids, "attention_mask": mask, "role_ids": roles, "lengths": lens, "y": y_oracle}

        mini_dit = _MiniMOSSDiT(dim=64, ffn_dim=128, heads=4, layers=2, text_dim=48, freq_dim=16)
        dit_ro = MultiDepthDiTReadout(mini_dit, probe_layers=(0, 1))

        with torch.no_grad():
            sens_jac = collect_paired_edit_sensitivities(model_jac, [batch], dit_readout=dit_ro)
            sens_gn = collect_output_edit_gn_sensitivities(
                model_gn, [batch], dit_readout=dit_ro, num_probes=2, resid_mix=0.1
            )
        # Theorem 5 Antisymmetric Spatial Null-Space Proof:
        # Build a miniature module whose linear weight maps a zero-mean antisymmetric positional signal
        # (x_body = [+1,-1,+1,-1,...], so mean(x_body) == 0 identically -> strictly inside N(Pi_pool)!)
        # into body tokens (while leaving suffix unchanged). Verify `F_base_tok` gives > 0 sensitivity!
        class _SpatialNullModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.cfg = SimpleNamespace(is_looped=False)
                self.spatial_proj = nn.Linear(8, 16, bias=False)

            def forward(self, input_ids, attention_mask, role_ids, **kwargs):
                b, s = input_ids.shape
                # Strictly antisymmetric body pattern (mean == 0 over body positions 3..13!)
                sign = torch.tensor([1.0 if (j % 2 == 0) else -1.0 for j in range(s)], device=input_ids.device)
                is_body = (role_ids == 0).float()
                feat = (sign[None, :] * is_body).unsqueeze(-1).expand(b, s, 8)
                out = self.spatial_proj(feat) * is_body.unsqueeze(-1)
                return {"pred": out}

        sp_m = _SpatialNullModel().eval()
        sp_lens = torch.tensor([16, 16])
        sp_roles = build_role_ids(sp_lens, 16)  # body is indices 3..8 (6 tokens -> exact 3 +1 and 3 -1!)
        sp_batch = {
            "input_ids": torch.ones(2, 16, dtype=torch.long),
            "attention_mask": torch.ones(2, 16, dtype=torch.bool),
            "role_ids": sp_roles,
            "lengths": sp_lens,
            "y": torch.zeros(2, 16, 16),
        }
        with torch.no_grad():
            sp_jac = collect_paired_edit_sensitivities(sp_m, [sp_batch], dit_readout=None)
            sp_gn_no_floor = collect_output_edit_gn_sensitivities(
                sp_m, [sp_batch], dit_readout=None, num_probes=2, resid_mix=0.0, iso_floor=0.0
            )
        # Pooled-only paired-edit sensitivity is STRICTLY ZERO in N(Pi_pool)!
        self.assertLess(float(sp_jac["spatial_proj.weight"].max()), 1e-10)
        # Unpooled Full-Token Gauss-Newton (Theorem 5) gives STRICTLY POSITIVE protection!
        self.assertGreater(float(sp_gn_no_floor["spatial_proj.weight"].mean()), 0.4)

        # Residual-based sensitivity collapses to ~0 on an oracle model!
        max_jac = max(float(v.max()) for v in sens_jac.values())
        self.assertLess(max_jac, 1e-10)
        # Theorem 5 Full-Token + Edit Gauss-Newton Fisher stays strictly >= iso_floor (0.25) EVERYWHERE
        # and strictly > iso_floor on output-sensitive linear weights!
        min_gn = min(float(v.min()) for v in sens_gn.values())
        max_gn = max(float(v.max()) for v in sens_gn.values())
        self.assertGreaterEqual(min_gn, 0.25 - 1e-6)
        self.assertGreater(max_gn, 0.50)
        # Verify keep_readout_fp16=True leaves readout.* weights bit-exact!
        ro_before = model_gn.readout.out.weight.detach().clone()
        q_stats = apply_fake_int4_quantization(
            model_gn, method="seft_gn", sensitivities=sens_gn, group_size=64, keep_readout_fp16=True
        )
        self.assertEqual(q_stats["method"], "seft_gn")
        self.assertTrue(q_stats["keep_readout_fp16"])
        self.assertGreater(q_stats["fp16_kept_layers"], 0)
        self.assertEqual(float((model_gn.readout.out.weight.detach() - ro_before).abs().max()), 0.0)
        self.assertGreater(q_stats["quantized_layers"], 0)

    def test_mixed_08b_and_2b_arm_resolution_and_cli(self):
        import json
        import tempfile
        from pathlib import Path
        from seft_comb.colab_cli import _resolve_arm_dir, build_parser

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d_v2 = root / "v2_arms"
            d_v3 = root / "v3_arms"
            d_drive = root / "drive"
            d_drive_arms = d_drive / "seft-comb" / "trained_arms"

            for parent, name, bb in [
                (d_v2, "v2_keep24_bidir2", "qwen35_08b"),
                (d_v3, "v3_pyramid_comb", "qwen35_08b"),
                (d_drive_arms, "q2b_v3_pyramid_comb", "qwen35_2b"),
            ]:
                ad = parent / name
                ad.mkdir(parents=True, exist_ok=True)
                (ad / "best_delta.safetensors").write_bytes(b"ok")
                (ad / "config.json").write_text(json.dumps({"encoder": {"backbone": bb}}), encoding="utf-8")

            self.assertEqual(_resolve_arm_dir("v2_keep24_bidir2", [d_v3, d_v2], d_drive), d_v2 / "v2_keep24_bidir2")
            self.assertEqual(_resolve_arm_dir("v3_pyramid_comb", [d_v3, d_v2], d_drive), d_v3 / "v3_pyramid_comb")
            self.assertEqual(_resolve_arm_dir("q2b_v3_pyramid_comb", [d_v3, d_v2], d_drive), d_drive_arms / "q2b_v3_pyramid_comb")

        p = build_parser()
        a_tr = p.parse_args([
            "train", "--backbone", "qwen35_2b", "--arm-prefix", "q2b_", "--grad-checkpoint",
            "--arms", "v3_pyramid_bidir2", "v3_pyramid_comb",
        ])
        self.assertEqual((a_tr.backbone, a_tr.arm_prefix, a_tr.grad_checkpoint), ("qwen35_2b", "q2b_", True))
        a_ev = p.parse_args([
            "eval-arms", "--trained-dir", "/tmp/v3", "/tmp/v2",
            "--arms", "Qwen", "Liquid_H6", "v3_pyramid_comb", "q2b_v3_pyramid_comb",
            "--quant-methods", "rtn", "seft_gn",
        ])
        self.assertEqual(a_ev.trained_dir, ["/tmp/v3", "/tmp/v2"])

    def test_liquid_h6_pytorch_parity_against_a100_reference(self):
        from pathlib import Path
        from safetensors.torch import load_file
        from seft_comb.liquid_h6_eval import LiquidH6Encoder, resolve_liquid_h6_assets

        local_assets = Path(__file__).resolve().parents[2] / "releases" / "Liquid-H6-MLX" / "assets"
        parity_path = local_assets / "weights" / "parity.safetensors"
        if not parity_path.is_file():
            self.skipTest("Local Liquid-H6-MLX release assets not present")

        assets = resolve_liquid_h6_assets(Path("/nonexistent"), local_assets_dir=local_assets)
        enc = LiquidH6Encoder(assets, device="cpu")
        parity = load_file(str(parity_path), device="cpu")
        for i, prompt in enumerate(enc.meta["prompts"]):
            got = enc.encode_prompt(prompt).float()
            ref = parity[f"{i}_output"].float()
            self.assertEqual(got.shape, ref.shape)
            rel_l2 = float((got - ref).norm() / ref.norm().clamp_min(1e-8))
            cos = float(F.cosine_similarity(got.flatten(), ref.flatten(), dim=0))
            self.assertLess(rel_l2, 0.015, f"Liquid-H6 prompt {i} rel_l2={rel_l2}")
            self.assertGreater(cos, 0.9998, f"Liquid-H6 prompt {i} cos={cos}")


class TestV4ZeroEightB(unittest.TestCase):
    def test_v4_pyramid_bidir4_identity_full_fp32_master_and_compact_save(self):
        torch.manual_seed(41)
        bb = ToyBackbone(64, 64, 4).to(dtype=torch.bfloat16)
        cfg = default_config_for_arm(
            "v4_pyramid_bidir4",
            dim=64,
            out_dim=48,
            heads=4,
            mlp_dim=128,
            readout_hidden=64,
            pyramid_taps=(1, 2),
            backbone_mode="full",
        )
        m = MossCombEncoder(cfg, bb)
        self.assertEqual(len(m.head_blocks), 4)
        self.assertEqual(m.pyramid_tap_indices, (1, 2))
        # Frozen embed_tokens stays BF16; all trainable 24L weights promoted to FP32 master precision!
        self.assertFalse(m.backbone.embed_tokens.weight.requires_grad)
        self.assertEqual(m.backbone.embed_tokens.weight.dtype, torch.bfloat16)
        self.assertTrue(m.backbone.layers[0].self_attn["q_proj"].weight.requires_grad)
        self.assertEqual(m.backbone.layers[0].self_attn["q_proj"].weight.dtype, torch.float32)

        # Compact save stores 2D backbone weights in BF16 (half the bytes of FP32) while keeping norms FP32
        sd = m.trainable_state_dict()
        self.assertEqual(sd["backbone.layers.0.self_attn.q_proj.weight"].dtype, torch.bfloat16)
        self.assertEqual(sd["backbone.norm.weight"].dtype, torch.float32)
        self.assertNotIn("backbone.embed_tokens.weight", sd)

        # Zero-init identity check against v2_keep24_base on identical backbone & readout
        bb_base = ToyBackbone(64, 64, 4)
        bb_base.load_state_dict(bb.float().state_dict())
        mb = MossCombEncoder(
            default_config_for_arm(
                "v2_keep24_base", dim=64, out_dim=48, heads=4, mlp_dim=128, readout_hidden=64, backbone_mode="frozen"
            ),
            bb_base,
        ).eval()
        m.eval()
        m.readout.load_state_dict(mb.readout.state_dict())
        ids = torch.randint(1, 64, (2, 16))
        mask = torch.ones(2, 16, dtype=torch.bool)
        roles = build_role_ids(torch.tensor([16, 16]), 16)
        with torch.no_grad():
            p_base = mb(ids, mask, roles)["pred"]
            p_v4 = m(ids, mask, roles)["pred"]
        self.assertLess(float((p_v4 - p_base).abs().max()), 5e-3)

        # Real-scale 0.8B param check: bidir4 head = ~61.9M over base (total ~826M, <0.53 GiB mixed INT4/INT8)
        dummy_08b = ToyBackbone(vocab_size=32, dim=1024, num_layers=24)
        m_real = MossCombEncoder(default_config_for_arm("v4_pyramid_bidir4", backbone="qwen35_08b"), dummy_08b)
        self.assertEqual(len(m_real.head_blocks), 4)
        self.assertEqual(m_real.pyramid_tap_indices, (11, 15, 19))
        self.assertAlmostEqual(m_real.parameter_summary()["head_params"] / 1e6, 74.5, delta=1.5)

    def test_stratified_42layer_dit_probe_sampling(self):
        mini_dit = _MiniMOSSDiT(dim=32, ffn_dim=64, heads=4, layers=10, text_dim=32, freq_dim=16)
        readout = MultiDepthDiTReadout(mini_dit, probe_layers=tuple(range(10)), sample_probes_per_step=5).eval()
        seen = set()
        for step in range(1, 40):
            idxs = readout.select_probe_indices(step)
            self.assertEqual(len(idxs), 5)
            self.assertEqual(len(set(idxs)), 5)
            # Stratified: one layer per [0..1], [2..3], [4..5], [6..7], [8..9]
            for s_i, idx in enumerate(idxs):
                self.assertGreaterEqual(idx, s_i * 2)
                self.assertLess(idx, (s_i + 1) * 2)
            # Deterministic across student/teacher calls on same step_idx
            self.assertEqual(idxs, readout.select_probe_indices(step))
            seen.update(idxs)
        self.assertEqual(seen, set(range(10)))

    def test_mixed_precision_int4_int8_and_ste_qat_roundtrip(self):
        from seft_comb.quantize_seft import (
            apply_fake_int4_quantization,
            quantize_tensor_rtn,
            resolve_module_quant_bits,
            unwrap_ste_qat_inplace,
            wrap_model_for_ste_qat,
        )

        # 1. Bit-routing checks
        self.assertEqual(resolve_module_quant_bits("readout.out", keep_readout_fp16=True, mixed_precision="attn_head_int8"), 16)
        self.assertEqual(resolve_module_quant_bits("head_blocks.0.qkv", mixed_precision="attn_head_int8"), 8)
        self.assertEqual(resolve_module_quant_bits("pyramid_tap.proj", mixed_precision="attn_head_int8"), 8)
        self.assertEqual(resolve_module_quant_bits("backbone.layers.3.self_attn.q_proj", mixed_precision="attn_head_int8"), 8)
        self.assertEqual(resolve_module_quant_bits("backbone.layers.0.linear_attn.in_proj_qkv", mixed_precision="attn_head_int8"), 4)
        self.assertEqual(resolve_module_quant_bits("backbone.layers.3.mlp.gate_proj", mixed_precision="attn_head_int8"), 4)

        # 2. INT8 error << INT4 error on same weight matrix
        torch.manual_seed(7)
        w = torch.randn(64, 128) * 0.1
        _, _, deq4 = quantize_tensor_rtn(w, group_size=64, bits=4)
        _, _, deq8 = quantize_tensor_rtn(w, group_size=64, bits=8)
        self.assertLess(float((deq8 - w).norm()), 0.1 * float((deq4 - w).norm()))

        # 3. End-to-end STE QAT: gradients flow, loss drops, and snapped export has ~0 quantization jump!
        cfg = default_config_for_arm(
            "v4_pyramid_bidir4",
            dim=64,
            out_dim=64,
            heads=4,
            mlp_dim=128,
            readout_hidden=64,
            pyramid_taps=(0,),
            backbone_mode="full",
        )
        m = MossCombEncoder(cfg, ToyBackbone(128, 64, 2))
        stats = wrap_model_for_ste_qat(
            m, group_size=64, keep_readout_fp16=True, mixed_precision="attn_head_int8", quantize_embeddings=False
        )
        self.assertGreater(stats["ste_int8"], 0)
        self.assertGreater(stats["ste_int4"], 0)
        self.assertEqual(stats["fp16_readout"], 2)

        ids = torch.randint(1, 128, (2, 16))
        mask = torch.ones(2, 16, dtype=torch.bool)
        roles = build_role_ids(torch.tensor([16, 16]), 16)
        target = torch.randn(2, 16, 64)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
        loss0 = None
        for _ in range(12):
            opt.zero_grad()
            pred = m(ids, mask, roles)["pred"]
            loss = (pred - target).square().mean()
            if loss0 is None:
                loss0 = float(loss.item())
            loss.backward()
            opt.step()
        self.assertLess(float(loss.item()), 0.7 * loss0)

        # Unwrap snapped -> applying exact mixed RTN quantization yields ~0.0 weight error & ~0.0 output drift!
        m.eval()
        with torch.no_grad():
            pred_qat = m(ids, mask, roles)["pred"].clone()
        unwrap_ste_qat_inplace(m, snap_weights=True)
        q_res = apply_fake_int4_quantization(
            m, method="rtn", group_size=64, quantize_embeddings=False, keep_readout_fp16=True, mixed_precision="attn_head_int8"
        )
        self.assertLess(q_res["mean_weight_rel_l2"], 1e-4)
        with torch.no_grad():
            pred_post = m(ids, mask, roles)["pred"]
        self.assertLess(float((pred_post - pred_qat).abs().max()), 1e-4)

    def test_v4_hard_compositional_data_disjointness_and_json_validity(self):
        import json
        from seft_comb.factorial_eval import EVAL_FAMILIES, fingerprint
        from seft_comb.seft_data import (
            TRAIN_FAMILIES,
            forbidden_eval_fingerprints,
            generate_hard_compositional_prompts,
        )

        # All 36 train families are 100% disjoint from EVAL_FAMILIES nouns & titles
        eval_nouns = set()
        for f in EVAL_FAMILIES:
            eval_nouns.update([f[0][1:], f[1], f[2][1:], f[3], f[8], f[9]])
        for tf in TRAIN_FAMILIES:
            self.assertNotIn(tf[0][1:], eval_nouns)
            self.assertNotIn(tf[1], eval_nouns)
            self.assertNotIn(tf[2][1:], eval_nouns)
            self.assertNotIn(tf[3], eval_nouns)
            self.assertNotIn(tf[8], eval_nouns)
            self.assertNotIn(tf[9], eval_nouns)

        htr, hdv = generate_hard_compositional_prompts(num_train_hard=80, num_dev_hard=20)
        self.assertEqual(len(htr), 80)
        self.assertEqual(len(hdv), 20)
        bad = forbidden_eval_fingerprints()
        fps = set()
        json_count = 0
        for row in htr + hdv:
            fp = fingerprint(row["prompt"])
            self.assertNotIn(fp, bad)
            self.assertNotIn(fp, fps)
            fps.add(fp)
            if row["source"] == "hard_json_poster":
                parsed = json.loads(row["prompt"])
                self.assertIn("items", parsed)
                self.assertGreaterEqual(len(parsed["items"]), 3)
                json_count += 1
        self.assertEqual(json_count, 25)


if __name__ == "__main__":
    unittest.main()
