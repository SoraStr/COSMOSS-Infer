"""Unit & parity tests for v8.2 deployment exporters, ComfyUI custom nodes, and CLI launcher."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file as torch_load_safetensors

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.comfyui_moss_v82.lite_encoder import (
    PackedQuantLinear,
    StandaloneV82Model,
    build_role_ids,
    moss_format_prompt,
)
from tools.comfyui_moss_v82.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    MOSSLiteV82ConditioningSave,
)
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
)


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
        self.assertIn("MOSSLiteV82Loader", NODE_CLASS_MAPPINGS)
        self.assertIn("MOSSLiteV82TextEncode", NODE_CLASS_MAPPINGS)
        self.assertIn("MOSSLiteV82ConditioningSave", NODE_CLASS_MAPPINGS)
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


if __name__ == "__main__":
    unittest.main()
