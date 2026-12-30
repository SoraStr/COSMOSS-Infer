"""Unit & parity tests for v8.2 deployment exporters, ComfyUI custom nodes, and CLI launcher."""

from __future__ import annotations

import ast
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file as torch_load_safetensors
from safetensors.torch import save_file as torch_save_safetensors

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.comfyui_moss_v82.lite_encoder import (
    MOSSLiteV82Encoder,
    PackedQuantLinear,
    StandaloneV82Model,
    _combine_cartridges,
    build_role_ids,
    load_cosmoss_cartridge,
    moss_format_prompt,
    splice_pre_suffix,
)
from tools.comfyui_moss_v82.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    COSMOSSApplyCartridge,
    MOSSLiteV82ConditioningSave,
)
from tools.seft_comb_deploy.cosmoss_cartridge import (
    CARTRIDGE_FORMAT,
    extract_teacher_cartridge,
    inspect_cartridge,
    merge_cartridges,
    optimize_cartridge,
    save_cartridge,
    validate_and_load_cartridge,
)
from tools.seft_comb_deploy.cosmoss_cartridge import main as cartridge_main
from tools.seft_comb_deploy.export_cpp_te import (
    convrot256_matrix,
    e4m3fn_u8_to_float,
    quantize_embed_int8,
    quantize_int8_convrot256,
    quantize_w4a8_convrot256,
    rotate_convrot256,
)
from tools.seft_comb_deploy.export_portable import (
    _hadamard_transform_weight,
    _quantize_group_sym,
    write_cosmoss_manifest,
)
from tools.seft_comb_deploy.moss_lite_gen import main as moss_lite_gen_main


def _cpp_hadamard_sign_ref(g: int, i: int, j: int) -> int:
    """Exact mirror of `mi::quant::hadamard_sign(g, i, j)` in src/weights/quant/quant_codec.cpp."""
    neg = 0
    n = (g.bit_length() - 1) // 2
    for _ in range(n):
        if ((i & 3) + (j & 3)) == 3:
            neg ^= 1
        i >>= 2
        j >>= 2
    return -1 if neg else 1


class TestConvRotAndW4A8BitExactness(unittest.TestCase):
    def test_convrot256_matches_cpp_quant_codec(self) -> None:
        h = convrot256_matrix()
        self.assertEqual(tuple(h.shape), (256, 256))
        # Orthogonal symmetric: H @ H == I
        eye_err = (h @ h - torch.eye(256)).abs().max().item()
        self.assertLess(eye_err, 1e-5)
        # Spot-check against C++ hadamard_sign formula across digits
        for i in (0, 1, 3, 7, 15, 63, 128, 255):
            for j in (0, 2, 3, 12, 42, 173, 255):
                expected = _cpp_hadamard_sign_ref(256, i, j) / 16.0
                self.assertAlmostEqual(float(h[i, j].item()), expected, places=7)

    def test_int8_convrot256_roundtrip_and_linear_equivalence(self) -> None:
        torch.manual_seed(0)
        w = torch.randn(32, 512) * 0.05
        x = torch.randn(4, 512)
        q, sc = quantize_int8_convrot256(w)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(sc.dtype, torch.float32)
        self.assertEqual(tuple(q.shape), (32, 512))
        self.assertEqual(tuple(sc.shape), (32,))

        # Simulate GPU INT8 ConvRot GEMM: (x @ H) @ (q * sc)^T == x @ w^T
        x_rot = rotate_convrot256(x)
        y_ref = x @ w.t()
        y_q = x_rot @ (q.float() * sc[:, None]).t()
        cos = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item()
        self.assertGreater(cos, 0.9998)

    def test_w4a8_convrot256_matches_cuda_w4a8_decode_kernel(self) -> None:
        torch.manual_seed(1)
        n, k, g = 64, 512, 16
        w = torch.randn(n, k) * 0.05
        x = torch.randn(4, k)
        packed, s_rel_u8, s_ch = quantize_w4a8_convrot256(w, group_size=g)
        self.assertEqual(tuple(packed.shape), (n, k // 2))
        self.assertEqual(tuple(s_rel_u8.shape), (n, k // g))
        self.assertEqual(tuple(s_ch.shape), (n,))
        self.assertEqual(packed.dtype, torch.uint8)

        # Exact simulation of src/kernels/quant/w4a8_decode.cu::decode_kernel<4>
        lo = (packed & 0x0F).to(torch.int32)
        hi = ((packed >> 4) & 0x0F).to(torch.int32)
        codes = torch.stack((lo, hi), dim=-1).reshape(n, k)
        levels = codes.float() - 8.0
        s_rel_f = e4m3fn_u8_to_float(s_rel_u8).repeat_interleave(g, dim=-1)
        q_int8 = torch.round(levels * s_rel_f).clamp(-127.0, 127.0)
        w_rot_rec = q_int8 * s_ch[:, None]

        y_ref = x @ w.t()
        y_rec = rotate_convrot256(x) @ w_rot_rec.t()
        cos = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_rec.flatten(), dim=0).item()
        self.assertGreater(cos, 0.993)

    def test_embed_int8_roundtrip(self) -> None:
        torch.manual_seed(2)
        emb = torch.randn(16, 256) * 0.1
        q, sc = quantize_embed_int8(emb, group_size=64)
        rec = (q.float().reshape(16, 4, 64) * sc.float()[:, :, None]).reshape(16, 256)
        cos = torch.nn.functional.cosine_similarity(emb.flatten(), rec.flatten(), dim=0).item()
        self.assertGreater(cos, 0.9998)


class TestPackedQuantLinearAndComfyNodes(unittest.TestCase):
    def test_packed_quant_linear_hadamard_w4_and_int8(self) -> None:
        torch.manual_seed(3)
        w = torch.randn(64, 256) * 0.05
        x = torch.randn(2, 12, 256, dtype=torch.bfloat16)
        y_ref = torch.nn.functional.linear(x.float(), w).to(torch.bfloat16)

        # Hadamard W4
        mod_path = "backbone.layers.0.mlp.gate_proj"
        w_rot = _hadamard_transform_weight(w, mod_path, block_size=256, seed=202606)
        qw, sc = _quantize_group_sym(w_rot, group_size=64, bits=4)
        from tools.comfyui_moss_v82.lite_encoder import _hadamard_signs

        lin4 = PackedQuantLinear(
            256, 64, bits=4, group_size=64, hadamard_block=256, hadamard_signs=_hadamard_signs(mod_path, 256, 202606)
        )
        lin4.qweight.copy_(qw)
        lin4.scales.copy_(sc)
        y4 = lin4(x)
        cos4 = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y4.float().flatten(), dim=0).item()
        self.assertGreater(cos4, 0.993)

        # INT8
        qw8, sc8 = _quantize_group_sym(w, group_size=64, bits=8)
        lin8 = PackedQuantLinear(256, 64, bits=8, group_size=64)
        lin8.qweight.copy_(qw8)
        lin8.scales.copy_(sc8)
        y8 = lin8(x)
        cos8 = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y8.float().flatten(), dim=0).item()
        self.assertGreater(cos8, 0.9997)

    def test_comfy_node_mappings_and_conditioning_save(self) -> None:
        for legacy_key in ("MOSSLiteV82Loader", "MOSSLiteV82TextEncode", "MOSSLiteV82ConditioningSave"):
            self.assertIn(legacy_key, NODE_CLASS_MAPPINGS)
        for cos_key in ("COSMOSSLoader", "COSMOSSTextEncode", "COSMOSSApplyCartridge", "COSMOSSConditioningSave"):
            self.assertIn(cos_key, NODE_CLASS_MAPPINGS)
            self.assertEqual(NODE_CLASS_MAPPINGS[cos_key].CATEGORY, "COSMOSS")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["COSMOSSLoader"], "COSMOSS Loader (<1 GiB)")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["COSMOSSTextEncode"], "COSMOSS Text Encode")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["COSMOSSApplyCartridge"], "COSMOSS Apply Cartridge")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["COSMOSSConditioningSave"], "COSMOSS Save Conditioning")
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), set(NODE_DISPLAY_NAME_MAPPINGS.keys()))

        # Verify role_ids & prompt formatting
        self.assertEqual(moss_format_prompt("  hello  "), "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n")
        roles = build_role_ids(12, torch.device("cpu"))
        self.assertEqual(roles[0].tolist(), [1, 2, 3, 0, 0, 4, 5, 6, 7, 8, 9, 10])

        # Verify MOSSLiteV82ConditioningSave writes exact [S, 4096] BF16 pair
        saver = MOSSLiteV82ConditioningSave()
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "pair.safetensors"
            pos = [[torch.randn(1, 14, 4096, dtype=torch.bfloat16), {}]]
            neg = [[torch.randn(1, 10, 4096, dtype=torch.bfloat16), {}]]
            (saved,) = saver.save(pos, str(out_p), negative=neg)
            sd = torch_load_safetensors(saved, device="cpu")
            self.assertEqual(tuple(sd["positive"].shape), (14, 4096))
            self.assertEqual(tuple(sd["negative"].shape), (10, 4096))
            self.assertEqual(sd["positive"].dtype, torch.bfloat16)

    def test_standalone_v82_head_parity_with_comb_encoder(self) -> None:
        """Verify StandaloneV82Model's bridge + pyramid + bidir + readout match comb_encoder.py bit-for-bit."""
        from tools.seft_comb.comb_encoder import (
            FullAttnPyramidTap,
            ProjectionReadout,
            ZeroInitAntiCausalBridge,
            ZeroInitResidualBidirBlock,
            compute_1d_rope,
        )

        torch.manual_seed(7)
        dim, bdim, heads, bheads, mlp, rhid, out_d = 128, 64, 4, 2, 256, 128, 256
        manifest = {
            "text_config": {
                "hidden_size": dim,
                "intermediate_size": mlp,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7},
            },
            "encoder": {
                "heads": heads,
                "mlp_dim": mlp,
                "bidir_depth": 1,
                "readout_hidden": rhid,
                "out_dim": out_d,
                "interleaved_layers": [1],
                "interleaved_bridge_dim": bdim,
                "pyramid_taps": [1],
            },
            "quantization": {},
        }
        sm = StandaloneV82Model(manifest).eval()

        # Copy bridge, pyramid, bidir, readout weights into comb_encoder modules and verify exact match
        ref_br = ZeroInitAntiCausalBridge(dim, heads, bridge_dim=bdim).eval()
        with torch.no_grad():
            torch.nn.init.normal_(ref_br.o_proj.weight, std=0.05)
        sm.interleaved_bridges["1"].load_state_dict(ref_br.state_dict())

        ref_pyr = FullAttnPyramidTap(dim, num_taps=2).eval()
        with torch.no_grad():
            ref_pyr.pyramid_gate.fill_(0.3)
            ref_pyr.tap_logits.copy_(torch.tensor([0.2, -0.4]))
        sm.pyramid_tap.load_state_dict(ref_pyr.state_dict())

        ref_bd = ZeroInitResidualBidirBlock(dim, heads, mlp).eval()
        with torch.no_grad():
            ref_bd.attn_gate.fill_(0.25)
            ref_bd.ffn_gate.fill_(-0.2)
        sm.head_blocks[0].load_state_dict(ref_bd.state_dict())

        ref_ro = ProjectionReadout(dim, rhid, out_d).eval()
        with torch.no_grad():
            ref_ro.role_mean.normal_(0, 0.1)
            ref_ro.role_scale.fill_(1.5)
        sm.readout.load_state_dict(ref_ro.state_dict())

        x = torch.randn(1, 14, dim, dtype=torch.float32)
        roles = build_role_ids(14, torch.device("cpu"))
        sin_b, cos_b = compute_1d_rope(14, bdim // bheads, x.device)
        sin_h, cos_h = compute_1d_rope(14, dim // heads, x.device)

        with torch.no_grad():
            # Bridge
            y_ref_b = ref_br(x)
            y_sm_b = sm.interleaved_bridges["1"](x, sin_b, cos_b)
            self.assertLess((y_ref_b.float() - y_sm_b.float()).abs().max().item(), 1e-5)

            # Pyramid
            y_ref_p = ref_pyr([x, y_ref_b])
            y_sm_p = sm.pyramid_tap([x, y_sm_b])
            self.assertLess((y_ref_p.float() - y_sm_p.float()).abs().max().item(), 1e-5)

            # Bidir
            y_ref_d = ref_bd(y_ref_p, sin_h, cos_h)
            y_sm_d = sm.head_blocks[0](y_sm_p, sin_h, cos_h)
            self.assertLess((y_ref_d.float() - y_sm_d.float()).abs().max().item(), 1e-5)

            # Readout
            y_ref_r = ref_ro(y_ref_d, roles).to(torch.bfloat16)
            y_sm_r = sm.readout(y_sm_d, roles)
            self.assertLess((y_ref_r.float() - y_sm_r.float()).abs().max().item(), 1e-3)
            cos = torch.nn.functional.cosine_similarity(y_ref_r.float().flatten(), y_sm_r.float().flatten(), dim=0).item()
            self.assertGreater(cos, 0.99999)


class TestCOSMOSSCartridgeAndEcosystem(unittest.TestCase):
    def test_cartridge_roundtrip_and_validation(self) -> None:
        torch.manual_seed(11)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hero.safetensors"
            toks = torch.randn(6, 4096)
            mid = torch.randn(2048)
            out = torch.randn(1, 4096)
            rep = save_cartridge(
                p,
                name="hero",
                source="teacher_9b_extract",
                trigger="<hero>",
                default_scale=0.8,
                tensors={"concept_tokens": toks, "concept_mid": mid, "concept_out": out},
                dtype="f32",
            )
            self.assertEqual(rep["format"], CARTRIDGE_FORMAT)
            self.assertEqual(rep["name"], "hero")
            self.assertEqual(rep["source"], "teacher_9b_extract")
            self.assertEqual(rep["trigger"], "<hero>")
            self.assertAlmostEqual(rep["default_scale"], 0.8, places=5)
            self.assertEqual(rep["tensors"]["concept_tokens"]["shape"], [6, 4096])
            self.assertEqual(rep["tensors"]["concept_mid"]["shape"], [1, 2048])
            self.assertEqual(rep["tensors"]["concept_out"]["shape"], [1, 4096])

            # Load identically through both toolkit and standalone zero-dep ComfyUI loader
            loaded_tk = validate_and_load_cartridge(p)
            loaded_cu = load_cosmoss_cartridge(p)
            for k in ("concept_tokens", "concept_mid", "concept_out"):
                self.assertLess((loaded_tk["tensors"][k] - loaded_cu["tensors"][k]).abs().max().item(), 1e-6)

            # Reject bad format, empty tensors, unknown key, non-finite values, and R > 256
            bad_fmt = Path(td) / "bad_fmt.safetensors"
            torch_save_safetensors({"concept_out": torch.zeros(1, 4096)}, str(bad_fmt), metadata={"format": "wrong"})
            with self.assertRaises(ValueError):
                load_cosmoss_cartridge(bad_fmt)

            bad_key = Path(td) / "bad_key.safetensors"
            torch_save_safetensors(
                {"unexpected": torch.zeros(1, 4096)}, str(bad_key), metadata={"format": CARTRIDGE_FORMAT}
            )
            with self.assertRaises(ValueError):
                load_cosmoss_cartridge(bad_key)

            bad_nan = Path(td) / "bad_nan.safetensors"
            t_nan = torch.zeros(2, 4096)
            t_nan[0, 0] = float("nan")
            torch_save_safetensors({"concept_tokens": t_nan}, str(bad_nan), metadata={"format": CARTRIDGE_FORMAT})
            with self.assertRaises(ValueError):
                load_cosmoss_cartridge(bad_nan)

            bad_r = Path(td) / "bad_r.safetensors"
            torch_save_safetensors(
                {"concept_tokens": torch.zeros(257, 4096)}, str(bad_r), metadata={"format": CARTRIDGE_FORMAT}
            )
            with self.assertRaises(ValueError):
                load_cosmoss_cartridge(bad_r)

    def test_standalone_v82_cartridge_exact_parity_with_comb_encoder(self) -> None:
        """Exact FP32 parity (`max_abs < 1e-5`) for concept_mid + concept_out + concept_tokens pre-suffix splice."""
        from tools.seft_comb.comb_encoder import (
            FullAttnPyramidTap,
            MossCombEncoder,
            ProjectionReadout,
            ZeroInitAntiCausalBridge,
            ZeroInitResidualBidirBlock,
            default_config_for_arm,
        )

        torch.manual_seed(17)
        dim, bdim, heads, mlp, rhid, out_d = 128, 64, 4, 256, 128, 256
        seq_len, r_tok = 14, 5
        embeds = torch.randn(1, seq_len, dim, dtype=torch.float32)
        roles = build_role_ids(seq_len, torch.device("cpu"))
        mask = torch.ones(1, seq_len, dtype=torch.bool)
        c_mid = torch.randn(1, dim, dtype=torch.float32) * 0.2
        c_out = torch.randn(1, out_d, dtype=torch.float32) * 0.3
        c_tok = torch.randn(1, r_tok, out_d, dtype=torch.float32) * 0.5

        manifest = {
            "text_config": {
                "hidden_size": dim,
                "intermediate_size": mlp,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "full_attention"],
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7},
            },
            "encoder": {
                "heads": heads,
                "mlp_dim": mlp,
                "bidir_depth": 1,
                "readout_hidden": rhid,
                "out_dim": out_d,
                "interleaved_layers": [0],
                "interleaved_bridge_dim": bdim,
                "pyramid_taps": [0],
            },
            "quantization": {},
        }
        sm = StandaloneV82Model(manifest).eval()

        # Use a passthrough mock backbone so both StandaloneV82Model & MossCombEncoder run identical layers
        class _PassthroughBackbone(torch.nn.Module):
            def __init__(self, ref_sm: StandaloneV82Model):
                super().__init__()
                self.layers = ref_sm.backbone.layers
                self.norm = ref_sm.backbone.norm

            def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
                x = embeds
                for layer in self.layers:
                    x = layer(x)
                x = self.norm(x)
                return type("Out", (), {"last_hidden_state": x})()

        # Build MossCombEncoder with non-zero bridge, pyramid, bidir, and readout weights copied identically
        cfg = default_config_for_arm(
            "v6_interleaved_bidir4",
            backbone="qwen35_2b",
            dim=dim,
            out_dim=out_d,
            heads=heads,
            mlp_dim=mlp,
            readout_hidden=rhid,
            bidir_depth=1,
            interleaved_layers=(0,),
            interleaved_bridge_dim=bdim,
            pyramid_taps=(0,),
            backbone_mode="frozen",
        )
        # Bypass strict keep_layers=24 check for this 2-layer synthetic parity test via object.__new__
        ref_enc = torch.nn.Module.__new__(MossCombEncoder)
        torch.nn.Module.__init__(ref_enc)
        ref_enc.cfg = cfg
        ref_enc.backbone = _PassthroughBackbone(sm)
        ref_enc.pyramid_tap_indices = (0,)
        ref_enc.pyramid_tap = FullAttnPyramidTap(dim, num_taps=2).eval()
        ref_enc.interleaved_layer_indices = (0,)
        ref_enc.interleaved_bridges = torch.nn.ModuleDict(
            {"0": ZeroInitAntiCausalBridge(dim, heads, bridge_dim=bdim).eval()}
        )
        ref_enc.head_blocks = torch.nn.ModuleList([ZeroInitResidualBidirBlock(dim, heads, mlp).eval()])
        ref_enc.readout = ProjectionReadout(dim, rhid, out_d).eval()
        ref_enc.plan_tokens = None
        ref_enc.plan_role_emb = None
        ref_enc.time_adapter = None
        ref_enc._bridge_valid_mask = None

        with torch.no_grad():
            torch.nn.init.normal_(ref_enc.interleaved_bridges["0"].o_proj.weight, std=0.05)
            ref_enc.pyramid_tap.pyramid_gate.fill_(0.3)
            ref_enc.pyramid_tap.tap_logits.copy_(torch.tensor([0.2, -0.4]))
            ref_enc.head_blocks[0].attn_gate.fill_(0.25)
            ref_enc.head_blocks[0].ffn_gate.fill_(-0.2)
            ref_enc.readout.role_mean.normal_(0, 0.1)
            ref_enc.readout.role_scale.fill_(1.5)

        sm.interleaved_bridges["0"].load_state_dict(ref_enc.interleaved_bridges["0"].state_dict())
        sm.pyramid_tap.load_state_dict(ref_enc.pyramid_tap.state_dict())
        sm.head_blocks[0].load_state_dict(ref_enc.head_blocks[0].state_dict())
        sm.readout.load_state_dict(ref_enc.readout.state_dict())

        def _bridge_hook(_mod, _inp, out):
            return ref_enc.interleaved_bridges["0"](out, valid_mask=ref_enc._bridge_valid_mask)

        hdl = ref_enc.backbone.layers[0].register_forward_hook(_bridge_hook)
        try:
            with torch.no_grad():
                ref_out = ref_enc(
                    torch.zeros(1, seq_len, dtype=torch.long),
                    mask,
                    roles,
                    concept_mid=c_mid,
                    concept_out=c_out,
                    concept_tokens=c_tok,
                )["pred"]
        finally:
            hdl.remove()
        with torch.no_grad():
            sm_out = sm.forward_from_embeds(
                embeds,
                roles,
                concept_mid=c_mid,
                concept_out=c_out,
                concept_tokens=c_tok,
                return_fp32=True,
            )

        self.assertEqual(tuple(ref_out.shape), (1, seq_len + r_tok, out_d))
        self.assertEqual(tuple(sm_out.shape), (1, seq_len + r_tok, out_d))
        max_abs = (ref_out.float() - sm_out.float()).abs().max().item()
        self.assertLess(max_abs, 1e-5)

        # Direct pre-suffix splice check: suffix stays at the last 7 slots verbatim
        toy = torch.arange(12 * 4, dtype=torch.float32).reshape(1, 12, 4)
        ins = torch.full((2, 4), -1.0)
        spliced = splice_pre_suffix(toy, ins)
        self.assertTrue(torch.equal(spliced[0, :5], toy[0, :5]))
        self.assertTrue(torch.equal(spliced[0, 5:7], ins))
        self.assertTrue(torch.equal(spliced[0, 7:], toy[0, 5:]))

    def test_apply_cartridge_chaining_and_empty_negative_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c1 = Path(td) / "c1.safetensors"
            c2 = Path(td) / "c2.safetensors"
            t1 = torch.full((2, 4096), 1.0)
            t2 = torch.full((3, 4096), 2.0)
            m1 = torch.full((1, 2048), 0.5)
            o2 = torch.full((1, 4096), 0.25)
            save_cartridge(c1, name="c1", source="teacher_9b_extract", tensors={"concept_tokens": t1, "concept_mid": m1})
            save_cartridge(c2, name="c2", source="few_shot_opt", tensors={"concept_tokens": t2, "concept_out": o2})

            base_handle = {"encoder": None, "bundle_path": td, "cartridges": []}
            node = COSMOSSApplyCartridge()
            (h1,) = node.apply(base_handle, str(c1), scale=0.5, enabled=True)
            (h_skip,) = node.apply(h1, str(c2), scale=2.0, enabled=False)
            (h2,) = node.apply(h1, str(c2), scale=2.0, enabled=True)

            # Input handles are never mutated
            self.assertEqual(len(base_handle["cartridges"]), 0)
            self.assertEqual(len(h1["cartridges"]), 1)
            self.assertEqual(len(h_skip["cartridges"]), 1)
            self.assertEqual(len(h2["cartridges"]), 2)

            cm, co, ct = _combine_cartridges(
                h2["cartridges"], seq_len=16, expected_mid_dim=2048, expected_out_dim=4096
            )
            assert cm is not None and co is not None and ct is not None
            self.assertAlmostEqual(float(cm.mean().item()), 0.25, places=5)
            self.assertAlmostEqual(float(co.mean().item()), 0.5, places=5)
            self.assertEqual(tuple(ct.shape), (1, 5, 4096))
            self.assertAlmostEqual(float(ct[0, :2].mean().item()), 0.5, places=5)
            self.assertAlmostEqual(float(ct[0, 2:].mean().item()), 4.0, places=5)

            # Verify MOSSLiteV82Encoder.encode bypasses cached empty_negative when cartridges are active
            class _FakeTok:
                def encode(self, _text, add_special_tokens=False):
                    return type("Enc", (), {"ids": list(range(12))})()

            class _FakeEmbed:
                def lookup(self, ids, device, dtype):
                    return torch.zeros(1, len(ids), 2048, device=device, dtype=dtype)

            class _FakeModel:
                def forward_from_embeds(self, embeds, roles, concept_mid=None, concept_out=None, concept_tokens=None):
                    out = torch.zeros(1, embeds.shape[1], 4096, dtype=torch.bfloat16)
                    if concept_out is not None:
                        out = (out.float() + concept_out.float()).to(torch.bfloat16)
                    if concept_tokens is not None:
                        out = splice_pre_suffix(out, concept_tokens)
                    return out

            enc = object.__new__(MOSSLiteV82Encoder)
            enc.manifest = {"text_config": {"hidden_size": 2048}, "encoder": {"out_dim": 4096}}
            enc.tokenizer = _FakeTok()
            enc.embed_table = _FakeEmbed()
            enc.empty_negative = torch.full((1, 10, 4096), 99.0, dtype=torch.bfloat16)
            enc._ov_compiled = None
            enc.model = _FakeModel()
            enc.device = torch.device("cpu")
            enc.dtype = torch.float32

            cached = enc.encode("")
            self.assertEqual(tuple(cached.shape), (1, 10, 4096))
            self.assertAlmostEqual(float(cached.mean().item()), 99.0, places=2)

            bypassed = enc.encode("", cartridges=h2["cartridges"])
            self.assertEqual(tuple(bypassed.shape), (1, 17, 4096))
            self.assertNotAlmostEqual(float(bypassed.mean().item()), 99.0, places=1)

    def test_cartridge_cli_extract_inspect_merge_optimize(self) -> None:
        torch.manual_seed(23)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            teacher_p = td_p / "teacher.safetensors"
            base_p = td_p / "base.safetensors"
            torch_save_safetensors({"positive": torch.randn(24, 4096, dtype=torch.bfloat16)}, str(teacher_p))
            torch_save_safetensors({"positive": torch.randn(24, 4096, dtype=torch.bfloat16)}, str(base_p))

            ext_svd = td_p / "ext_svd.safetensors"
            ext_pool = td_p / "ext_pool.safetensors"
            opt_p = td_p / "opt.safetensors"
            mrg_cat = td_p / "mrg_cat.safetensors"
            mrg_bl = td_p / "mrg_bl.safetensors"

            # extract-teacher (CLI SVD + library pool)
            buf = io.StringIO()
            with redirect_stdout(buf):
                cartridge_main(
                    [
                        "extract-teacher",
                        "--input", str(teacher_p),
                        "--baseline", str(base_p),
                        "--name", "t_svd",
                        "--trigger", "ceramic_owl",
                        "--num-tokens", "6",
                        "--method", "svd",
                        "-o", str(ext_svd),
                    ]
                )
            rep_svd = json.loads(buf.getvalue())
            self.assertEqual(rep_svd["source"], "teacher_9b_extract")
            self.assertEqual(rep_svd["tensors"]["concept_tokens"]["shape"], [6, 4096])
            self.assertEqual(rep_svd["tensors"]["concept_out"]["shape"], [1, 4096])

            rep_pool = extract_teacher_cartridge(
                torch_load_safetensors(str(teacher_p))["positive"],
                name="t_pool",
                num_tokens=6,
                method="pool",
                output_path=ext_pool,
            )
            self.assertEqual(rep_pool["tensors"]["concept_tokens"]["shape"], [6, 4096])

            # optimize (CLI & library loss reduction check)
            rep_opt = optimize_cartridge(
                torch_load_safetensors(str(teacher_p))["positive"],
                name="opt_owl",
                num_tokens=4,
                steps=25,
                lr=0.1,
                l2_reg=1e-4,
                include_out=True,
                output_path=opt_p,
            )
            self.assertEqual(rep_opt["source"], "few_shot_opt")
            self.assertLess(rep_opt["optimization"]["final_loss"], rep_opt["optimization"]["initial_loss"])
            self.assertEqual(rep_opt["tensors"]["concept_tokens"]["shape"], [4, 4096])
            self.assertEqual(rep_opt["tensors"]["concept_out"]["shape"], [1, 4096])

            # inspect via CLI
            buf_ins = io.StringIO()
            with redirect_stdout(buf_ins):
                cartridge_main(["inspect", str(opt_p)])
            self.assertEqual(json.loads(buf_ins.getvalue())["name"], "opt_owl")

            # merge concat (6 + 4 = 10 tokens) and blend (6 + 6 = 6 tokens)
            rep_cat = merge_cartridges(
                [(ext_svd, 1.0), (opt_p, 0.5)],
                output_path=mrg_cat,
                name="merged_cat",
                mode="concat",
            )
            self.assertEqual(rep_cat["source"], "merged")
            self.assertEqual(rep_cat["tensors"]["concept_tokens"]["shape"], [10, 4096])

            rep_bl = merge_cartridges(
                [(ext_svd, 0.6), (ext_pool, 0.4)],
                output_path=mrg_bl,
                name="merged_bl",
                mode="blend",
            )
            self.assertEqual(rep_bl["tensors"]["concept_tokens"]["shape"], [6, 4096])
            self.assertEqual(inspect_cartridge(mrg_bl)["format"], CARTRIDGE_FORMAT)

    def test_cosmoss_manifest_and_launcher_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "COSMOSS"
            cdir.mkdir()
            (cdir / "cosmoss-dit-8step-int4.safetensors").write_bytes(b"stub")
            (cdir / "cartridges").mkdir()
            cart_p = cdir / "cartridges" / "style.safetensors"
            save_cartridge(cart_p, name="style", source="teacher_9b_extract", tensors={"concept_out": torch.zeros(1, 4096)})

            doc = write_cosmoss_manifest(cdir)
            self.assertEqual(doc["format"], "cosmoss-bundle-v1")
            self.assertEqual(doc["name"], "COSMOSS")
            self.assertEqual(doc["version"], "1.0.0")
            for k in ("tokenizer", "vae", "text_encoder", "dit", "dmd8", "base_defaults", "cartridges_dir"):
                self.assertIn(k, doc)
            for dk in ("8step_nvfp4", "8step_int4", "8step_int8", "base_nvfp4", "base_int4", "base_int8"):
                self.assertIn(dk, doc["dit"])
            for mk in ("time_embedding", "dataspace", "steps", "cfg", "baked_lora"):
                self.assertIn(mk, doc["dmd8"])
            self.assertEqual(doc["base_defaults"], {"steps": 20, "cfg": 3.0})

            filtered = write_cosmoss_manifest(cdir, only_existing=True)
            self.assertEqual(list(filtered["dit"].keys()), ["8step_int4"])

            # Verify moss_lite_gen dry-run forwards --cartridge & --cartridge-scale and omits auto tier/steps/cfg
            with patch("subprocess.run") as mock_run:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    moss_lite_gen_main(
                        [
                            "--model", str(cdir),
                            "--cartridge", "style",
                            "--cartridge-scale", "0.75",
                            "--cartridge", str(cart_p),
                            "--prompt", "test prompt",
                            "-o", str(cdir / "out.png"),
                            "--dry-run",
                        ]
                    )
                mock_run.assert_not_called()
            line = buf.getvalue()
            self.assertIn(f"--cartridge {cart_p.resolve()}", line)
            self.assertIn("--cartridge-scale 0.75", line)
            self.assertNotIn("--tier ", line)
            self.assertNotIn("--steps ", line)
            self.assertNotIn("--cfg ", line)

    def test_workflows_and_mlx_encoder_syntax(self) -> None:
        wf_dir = REPO_ROOT / "tools" / "comfyui_moss_v82" / "workflows"
        for fn, expected_dit, expected_steps, expected_cfg in (
            ("cosmoss_8step_txt2img.json", "cosmoss-dit-8step-int4.safetensors", 8, 1.0),
            ("cosmoss_img2img_inpaint.json", "cosmoss-dit-base-int4.safetensors", 20, 3.0),
        ):
            data = json.loads((wf_dir / fn).read_text(encoding="utf-8"))
            nodes = {n["id"]: n for n in data["nodes"]}
            types = {n["type"] for n in nodes.values()}
            self.assertIn("COSMOSSLoader", types)
            self.assertIn("COSMOSSApplyCartridge", types)
            self.assertIn("COSMOSSTextEncode", types)
            self.assertIn("KSampler", types)

            # Verify every link references valid source/target node IDs and slot indices
            for link_id, src_id, src_slot, dst_id, dst_slot, link_type in data["links"]:
                self.assertIn(src_id, nodes, f"{fn} link {link_id} missing src node {src_id}")
                self.assertIn(dst_id, nodes, f"{fn} link {link_id} missing dst node {dst_id}")
                self.assertLess(src_slot, len(nodes[src_id]["outputs"]))
                self.assertLess(dst_slot, len(nodes[dst_id]["inputs"]))
                self.assertEqual(nodes[src_id]["outputs"][src_slot]["type"], link_type)
                self.assertEqual(nodes[dst_id]["inputs"][dst_slot]["type"], link_type)

            unet = next(n for n in nodes.values() if n["type"] == "UNETLoader")
            sampler = next(n for n in nodes.values() if n["type"] == "KSampler")
            self.assertEqual(unet["widgets_values"][0], expected_dit)
            self.assertEqual(sampler["widgets_values"][2], expected_steps)
            self.assertEqual(sampler["widgets_values"][3], expected_cfg)

        # Ensure mlx_encoder.py parses cleanly and keeps zero torch imports
        mlx_src = (REPO_ROOT / "tools" / "seft_comb_deploy" / "mlx_encoder.py").read_text(encoding="utf-8")
        tree = ast.parse(mlx_src)
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        self.assertFalse(any(m == "torch" or m.startswith("torch.") for m in imports))

    def test_train_images_pack_rgba_and_flow_gradient_flow(self) -> None:
        import numpy as np
        from PIL import Image

        from seft_comb_deploy.cosmoss_cartridge_train import (
            EncodedSample,
            compute_bucket_size,
            load_image_views,
            pack_flux2_latents,
            run_cartridge_flow_training,
            unpack_flux2_latents,
        )

        # 1. Aspect-ratio-preserving multiple-of-16 bucket math
        self.assertEqual(compute_bucket_size(1200, 1600, max_edge=512), (384, 512))
        self.assertEqual(compute_bucket_size(1100, 619, max_edge=512), (512, 288))
        self.assertEqual(compute_bucket_size(640, 640, max_edge=512), (512, 512))

        # 2. Exact FLUX.2 latent pack <-> unpack inverse
        torch.manual_seed(7)
        z = torch.randn(2, 32, 8, 6, dtype=torch.float32)
        bn_mean = torch.randn(128, dtype=torch.float32)
        bn_var = torch.rand(128, dtype=torch.float32) + 0.2
        packed = pack_flux2_latents(z, bn_mean, bn_var, 1e-5)
        self.assertEqual(tuple(packed.shape), (2, 128, 4, 3))
        recovered = unpack_flux2_latents(packed, bn_mean, bn_var, 1e-5)
        self.assertLess(float((recovered - z).abs().max().item()), 1e-5)

        # 3. Alpha-aware RGBA loading creates 2 backdrop variants (+ flips = 4 views) and downweights transparent bg
        with tempfile.TemporaryDirectory() as td:
            rgba_p = Path(td) / "sprite.png"
            arr = np.zeros((128, 128, 4), dtype=np.uint8)
            arr[32:96, 32:96, :3] = 200
            arr[32:96, 32:96, 3] = 255
            Image.fromarray(arr, mode="RGBA").save(rgba_p)
            views = load_image_views(rgba_p, max_edge=256, hflip=True, rgba_bg_weight=0.2)
            self.assertEqual(len(views), 4)
            img_t, w_lat, _ = views[0]
            self.assertEqual(tuple(img_t.shape), (3, 256, 256))
            self.assertEqual(tuple(w_lat.shape), (1, 16, 16))
            self.assertGreater(float(w_lat[0, 8, 8].item()), float(w_lat[0, 0, 0].item()) * 3.0)
            self.assertAlmostEqual(float(w_lat.mean().item()), 1.0, places=4)

        # 4. End-to-end differentiable Flow-Matching loop optimizes ONLY concept_tokens and reduces loss
        class _MiniDit(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(64, 32, bias=False)
                self.lat_proj = torch.nn.Conv2d(16, 32, 1, bias=False)
                self.out_proj = torch.nn.Conv2d(32, 16, 1, bias=False)

            def rope(self, h: int, w: int, s: int, device: torch.device) -> torch.Tensor:
                return torch.zeros(1, h * w + s, 8, device=device)

            def text_embedder(self, x: torch.Tensor, _rope: torch.Tensor) -> torch.Tensor:
                return self.proj(x)

        dit = _MiniDit()
        init_tok = torch.randn(4, 64)
        base_c = torch.randn(12, 64)
        gen_c = torch.randn(10, 64)
        samples = [
            EncodedSample(
                name="s0",
                latent=torch.randn(16, 4, 4),
                fg_weight=torch.ones(1, 4, 4),
                caption="cap0",
            )
        ]

        def _fake_mod(_dit, _t, device):
            return torch.zeros(1, 6, 32, device=device), torch.zeros(1, 2, 32, device=device)

        def _fake_vel(d, x_t, refined, _rope, _mask, _mod, _head, checkpoint_layers=True):
            _ = checkpoint_layers
            # Combine spatial latents with pooled refined text so gradients flow directly into concept_tokens
            ctx = refined.mean(dim=1).unsqueeze(-1).unsqueeze(-1)
            return d.out_proj(d.lat_proj(x_t) + ctx)

        final_tok, stats = run_cartridge_flow_training(
            dit=dit,
            samples=samples,
            caption_conds={"cap0": base_c},
            generic_cond=gen_c,
            init_tokens=init_tok,
            steps=12,
            grad_accum=2,
            lr=1e-1,
            warmup_steps=2,
            anchor_reg=1e-4,
            caption_drop_prob=0.0,
            ema_decay=0.5,
            log_every=0,
            seed=11,
            dit_velocity_fn=_fake_vel,
            timestep_mod_fn=_fake_mod,
        )
        self.assertEqual(tuple(final_tok.shape), (4, 64))
        self.assertTrue(bool(torch.isfinite(final_tok).all().item()))
        self.assertGreater(stats["anchor_drift_l2"], 1e-3)
        self.assertGreater(stats["mean_grad_norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
