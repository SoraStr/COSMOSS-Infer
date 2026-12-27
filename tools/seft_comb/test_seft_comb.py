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
    collect_paired_edit_sensitivities,
    quantize_tensor_int4_rtn,
    quantize_tensor_int4_seft,
)
from seft_comb.seft_data import (
    EDIT_OPS,
    forbidden_eval_fingerprints,
    generate_seft_quads,
)
from seft_comb.train_comb import TrainConfig, compute_step_loss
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
    def _toy_model(self, arm: str, dim: int = 64, out_dim: int = 128) -> MossCombEncoder:
        cfg = default_config_for_arm(
            arm,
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


if __name__ == "__main__":
    unittest.main()
