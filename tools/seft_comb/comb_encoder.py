"""Qwen3.5-0.8B (L0-L19) + Looped Dual-Track COMB Encoder Architectures.

Implements 5 controlled ablation arms on the exact MOSS teacher token grid (vocab=248,320):
  - arm0_full24:        Full 24L Qwen3.5-0.8B text-only + projection readout (vanilla baseline)
  - arm1_bidir4:        Pruned L0-L19 + 4 untied Bidirectional QK-Norm Transformer blocks
  - arm2_loop_bidir:    Pruned L0-L19 + 1 weight-shared Looped Bidirectional block (anchor re-injection)
  - arm3_loop_comb:     Pruned L0-L19 + 1 weight-shared Looped Dual-Track COMB block
                        (Salience-Gated Slot Read + Non-Commutative Gated-Bilinear Slot Operators
                         + Gated Slot->Token Write-Back + do(slot) causal intervention hook)
  - arm4_loop_comb_seft: Same architecture as arm3_loop_comb, trained with SEFT-28 cross-scene
                        contrast + zero-effect invariance + slot counterfactual supervision.

Design invariants from SEFT & COMB research:
  1. NO step-index embeddings in looped blocks -> true stationary Markov kernel enabling
     test-time loop scaling T in {1, 2, 4, 6, 8}.
  2. H_0 anchor re-injection + QK-RMSNorm + zero-init residual gates prevent loop drift/collapse.
  3. NO hard discrete symbol classifier attached directly to the bottleneck (SEFT-14/24 warning);
     convergence/halting diagnostics are detached (COMB Stage 4).
  4. Exact 1-to-1 token alignment with MOSS Qwen3.5-9B tokenizer (zero resampling, zero static lex table).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN08_REPO = "Qwen/Qwen3.5-0.8B"
QWEN08_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
QWEN2B_REPO = "Qwen/Qwen3.5-2B"
QWEN2B_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"

BACKBONE_SPECS: dict[str, dict[str, Any]] = {
    "qwen35_08b": {
        "repo": QWEN08_REPO,
        "revision": QWEN08_REVISION,
        "dim": 1024,
        "heads": 8,
        "mlp_dim": 3584,
        "readout_hidden": 2048,
        "op_hidden": 384,
        "slot_mlp_dim": 1536,
        "local_mlp_dim": 2560,
        "num_layers": 24,
        "full_attn_layers": (3, 7, 11, 15, 19, 23),
    },
    "qwen35_2b": {
        "repo": QWEN2B_REPO,
        "revision": QWEN2B_REVISION,
        "dim": 2048,
        "heads": 16,
        "mlp_dim": 5120,
        "readout_hidden": 3072,
        "op_hidden": 512,
        "slot_mlp_dim": 2048,
        "local_mlp_dim": 3584,
        "num_layers": 24,
        "full_attn_layers": (3, 7, 11, 15, 19, 23),
    },
}
VALID_BACKBONES = tuple(BACKBONE_SPECS.keys())

VALID_ARMS = (
    "arm0_full24",
    "arm1_bidir4",
    "arm2_loop_bidir",
    "arm3_loop_comb",
    "arm4_loop_comb_seft",
    # v2 Keep-24L parameter-matched arms (~30.5M added on top of intact L0-L23)
    "v2_keep24_base",
    "v2_keep24_bidir2",
    "v2_keep24_comb_v2",
    # v3 Keep-24L + 4-tap Full-Attention Pyramid + DiT-Native / Role-Decoupled COMB-v3
    "v3_pyramid_bidir2",
    "v3_pyramid_comb",
    # v4 0.8B Keep-24L + 4-tap Full-Attention Pyramid + 4 Zero-Init Bidirectional Blocks
    "v4_pyramid_bidir4",
    # v6 Keep-24L + Zero-Init Interleaved Anti-Causal Bridges @ Full-Attn (3,7,11,15,19)
    #    + 4-tap Pyramid + 4 Zero-Init Bidirectional Blocks
    "v6_interleaved_bidir4",
    # v7 MOSS-DiT-Native: All-6 Full-Attn Pyramid (3,7,11,15,19,23) + 5 Interleaved Anti-Causal Bridges
    #    + Pre-Suffix <PLAN_1..4> Spatial Registers (RoPE Δ=8..11) + Zero-Init TimestepConditionAdapter
    "v7_moss_dit_bidir4",
    # v8 High-Ceiling Targeted Neurogenesis: v6 Champion Interleaved-Bidir4 + All-6 Full-Attn Pyramid
    #    + Contrastive CT-Scan Eviction & Zero-Drift Rebirth of ~30% Code/Math FFN Neurons (~272M params)
    #    + LoRA r=64 on Attention/GDN (0 extra total params, 0 extra inference VRAM!)
    "v8_neuro_interleaved_bidir4",
)

# MOSS chat template token IDs (identical in Qwen3.5-0.8B and MOSS-Image 9B)
MOSS_PREFIX_STR = "<|im_start|>user\n"
MOSS_SUFFIX_STR = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
MOSS_PREFIX_IDS = (248045, 846, 198)
MOSS_SUFFIX_IDS = (248046, 198, 248045, 74455, 198, 248068, 198)


def moss_format_prompt(prompt: str) -> str:
    text = prompt.strip()
    if text.startswith("<tool_response>") and text.endswith("</tool_response>"):
        raise ValueError("MOSS rejects a tool response as the only user prompt")
    return MOSS_PREFIX_STR + text + MOSS_SUFFIX_STR


def build_role_ids(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Assign exact template role IDs:
    0 = body tokens, 1..3 = 3 prefix tokens, 4..10 = 7 chat suffix tokens, 0 on pad.
    """
    device = lengths.device
    bsz = lengths.shape[0]
    roles = torch.zeros(bsz, max_len, dtype=torch.long, device=device)
    for b in range(bsz):
        n = int(lengths[b].item())
        if n < 10:
            raise ValueError(f"MOSS prompt must have >= 10 tokens (3 prefix + 7 suffix), got {n}")
        roles[b, 0] = 1
        roles[b, 1] = 2
        roles[b, 2] = 3
        roles[b, n - 7 : n] = torch.arange(4, 11, device=device)
    return roles


@dataclass(frozen=True)
class EncoderConfig:
    arm: str = "arm3_loop_comb"
    backbone: str = "qwen35_08b"
    dim: int = 1024
    out_dim: int = 4096
    heads: int = 8
    mlp_dim: int = 3584
    readout_hidden: int = 2048
    keep_layers: int = 20  # 24 for full24 / v2_keep24_*, 20 for v1 pruned arms
    bidir_depth: int = 4   # 4 for arm1_bidir4, 2 for v2_keep24_bidir2
    num_slots: int = 12    # K active working-memory COMB slots (+1 Sink slot in COMB-v2)
    num_ops: int = 4       # M_op asymmetric gated-bilinear operators
    op_hidden: int = 512   # 512 for v1 / 2B, 384 for 0.8B param-matched COMB-v2
    slot_mlp_dim: int = 2048  # 2048 for v1 / 2B, 1536 for 0.8B param-matched COMB-v2
    local_mlp_dim: int = 2560  # local token FFN in COMB-v2/v3 (parameter-matched)
    conv_kernel: int = 5   # local depthwise conv receptive field in COMB-v2/v3
    pyramid_taps: tuple[int, ...] = (11, 15, 19)  # upper full-attention taps fused with L23 in v3_*
    interleaved_layers: tuple[int, ...] = (3, 7, 11, 15, 19)  # internal Full-Attn layers with anti-causal bridges in v6_*
    interleaved_bridge_dim: int = 0  # 0 -> auto dim // 2 (512 @ 0.8B, 1024 @ 2B)
    num_plan_tokens: int = 0  # v7 MOSS-DiT Innovation #2: 4 learnable pre-suffix spatial-plan registers (RoPE Δ=8..11)
    use_time_adapter: bool = False  # v7 MOSS-DiT Innovation #4b: zero-init timestep-aware dual-phase conditioning
    neuro_evict_frac: float = 0.0  # v8 Targeted Neurogenesis: fraction of code/math FFN neurons evicted & reborn (0.30 for v8_*)
    default_loops: int = 4
    dropout: float = 0.0
    backbone_mode: str = "lora"  # 'lora' | 'partial' | 'frozen' | 'full'
    lora_rank: int = 32
    lora_alpha: float = 64.0
    lora_from_layer: int = 0
    unfreeze_from_layer: int = 16  # used when backbone_mode == 'partial'

    def validate(self) -> None:
        if self.arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm: {self.arm}")
        if self.backbone not in VALID_BACKBONES:
            raise ValueError(f"Unknown backbone: {self.backbone}")
        if self.dim % (2 * self.heads) != 0:
            raise ValueError("dim must be divisible by 2 * heads")
        max_layers = BACKBONE_SPECS[self.backbone]["num_layers"]
        if (
            self.arm
            in (
                "arm0_full24",
                "v2_keep24_base",
                "v2_keep24_bidir2",
                "v2_keep24_comb_v2",
                "v3_pyramid_bidir2",
                "v3_pyramid_comb",
                "v4_pyramid_bidir4",
                "v6_interleaved_bidir4",
                "v7_moss_dit_bidir4",
                "v8_neuro_interleaved_bidir4",
            )
            and self.keep_layers != max_layers
        ):
            raise ValueError(f"{self.arm} requires keep_layers={max_layers}")
        if self.backbone_mode not in ("lora", "partial", "frozen", "full"):
            raise ValueError(f"Unknown backbone_mode: {self.backbone_mode}")

    @property
    def is_looped(self) -> bool:
        return self.arm in (
            "arm2_loop_bidir",
            "arm3_loop_comb",
            "arm4_loop_comb_seft",
            "v2_keep24_comb_v2",
            "v3_pyramid_comb",
        )

    @property
    def has_comb(self) -> bool:
        return self.arm in (
            "arm3_loop_comb",
            "arm4_loop_comb_seft",
            "v2_keep24_comb_v2",
            "v3_pyramid_comb",
        )

    @property
    def is_comb_v2(self) -> bool:
        return self.arm in ("v2_keep24_comb_v2", "v3_pyramid_comb")

    @property
    def is_v3(self) -> bool:
        return self.arm in (
            "v3_pyramid_bidir2",
            "v3_pyramid_comb",
            "v4_pyramid_bidir4",
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
            "v8_neuro_interleaved_bidir4",
        )

    @property
    def uses_pyramid(self) -> bool:
        return self.arm in (
            "v3_pyramid_bidir2",
            "v3_pyramid_comb",
            "v4_pyramid_bidir4",
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
            "v8_neuro_interleaved_bidir4",
        )

    @property
    def uses_interleaved_anticausal(self) -> bool:
        return self.arm in (
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
            "v8_neuro_interleaved_bidir4",
        )

    @property
    def is_v7(self) -> bool:
        return self.arm == "v7_moss_dit_bidir4"

    @property
    def is_v8(self) -> bool:
        return self.arm == "v8_neuro_interleaved_bidir4" or self.neuro_evict_frac > 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pyramid_taps"] = list(self.pyramid_taps)
        d["interleaved_layers"] = list(self.interleaved_layers)
        return d


def default_config_for_arm(arm: str, backbone: str = "qwen35_08b", **overrides: Any) -> EncoderConfig:
    if backbone not in BACKBONE_SPECS:
        raise ValueError(f"Unknown backbone: {backbone}")
    spec = BACKBONE_SPECS[backbone]
    base: dict[str, Any] = {
        "arm": arm,
        "backbone": backbone,
        "dim": spec["dim"],
        "heads": spec["heads"],
        "mlp_dim": spec["mlp_dim"],
        "readout_hidden": spec["readout_hidden"],
    }
    if arm in (
        "arm0_full24",
        "v2_keep24_base",
        "v2_keep24_bidir2",
        "v2_keep24_comb_v2",
        "v3_pyramid_bidir2",
        "v3_pyramid_comb",
        "v4_pyramid_bidir4",
        "v6_interleaved_bidir4",
        "v7_moss_dit_bidir4",
        "v8_neuro_interleaved_bidir4",
    ):
        base["keep_layers"] = spec["num_layers"]
    else:
        base["keep_layers"] = 20
    if arm in ("v2_keep24_bidir2", "v3_pyramid_bidir2"):
        base["bidir_depth"] = 2
    elif arm in (
        "v4_pyramid_bidir4",
        "v6_interleaved_bidir4",
        "v7_moss_dit_bidir4",
        "v8_neuro_interleaved_bidir4",
    ):
        base["bidir_depth"] = 4
    if arm == "v7_moss_dit_bidir4":
        # v7 MOSS-DiT-Native defaults: ALL 6 Full-Attn taps (3,7,11,15,19 + L23),
        # 4 pre-suffix spatial-plan registers, and zero-init timestep dual-phase adapter!
        base["pyramid_taps"] = (3, 7, 11, 15, 19)
        base["num_plan_tokens"] = 4
        base["use_time_adapter"] = True
    elif arm == "v8_neuro_interleaved_bidir4":
        # v8 Targeted Neurogenesis defaults: ALL 6 Full-Attn taps (3,7,11,15,19 + L23),
        # 5 interleaved anti-causal bridges, 4L Bidir head, 30% FFN code/math eviction & rebirth,
        # and LoRA r=64 on Attention/GDN!
        base["pyramid_taps"] = (3, 7, 11, 15, 19)
        base["neuro_evict_frac"] = 0.30
        base["lora_rank"] = 64
        base["lora_alpha"] = 128.0
    elif arm in ("v2_keep24_comb_v2", "v3_pyramid_comb"):
        # Parameter-matched against bidir2 at both 0.8B (~30.6M) and 2B (~98.1M)
        base["op_hidden"] = spec["op_hidden"]
        base["slot_mlp_dim"] = spec["slot_mlp_dim"]
        base["local_mlp_dim"] = spec["local_mlp_dim"]
    if "pyramid_taps" in overrides and isinstance(overrides["pyramid_taps"], list):
        overrides["pyramid_taps"] = tuple(overrides["pyramid_taps"])
    if "interleaved_layers" in overrides and isinstance(overrides["interleaved_layers"], list):
        overrides["interleaved_layers"] = tuple(overrides["interleaved_layers"])
    base.update(overrides)
    cfg = EncoderConfig(**base)
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# Lightweight Zero-Dependency LoRA Wrapper (mergeable for zero-overhead export)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        w = self.base.weight.float() + (self.lora_b @ self.lora_a) * self.scaling
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(w.to(self.base.weight.dtype))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


LORA_TARGET_NAMES = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
)


def apply_backbone_adaptation(backbone: nn.Module, cfg: EncoderConfig) -> dict[str, int]:
    """Configure freeze / LoRA / partial unfreeze on Qwen3.5-0.8B text backbone."""
    for p in backbone.parameters():
        p.requires_grad_(False)

    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise AttributeError("Backbone must expose `.layers` ModuleList")

    wrapped = 0
    if cfg.backbone_mode == "full":
        # Unfreeze all 24 layers (including GDN A_log / dt_bias / conv1d / norms) in FP32 master
        # precision while keeping embed_tokens frozen in BF16 to preserve unseen vocab generalization!
        for name, p in backbone.named_parameters():
            if not name.startswith("embed_tokens"):
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad_(True)
    elif cfg.backbone_mode == "partial":
        for idx in range(cfg.unfreeze_from_layer, len(layers)):
            for p in layers[idx].parameters():
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad_(True)
        if hasattr(backbone, "norm"):
            for p in backbone.norm.parameters():
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad_(True)
    elif cfg.backbone_mode == "lora":
        skip_mlp_lora = bool(cfg.is_v8)
        mlp_names = {"gate_proj", "up_proj", "down_proj"}
        for idx in range(cfg.lora_from_layer, len(layers)):
            layer = layers[idx]
            for parent_name, parent_mod in list(layer.named_modules()):
                for child_name, child in list(parent_mod.named_children()):
                    if skip_mlp_lora and child_name in mlp_names:
                        continue
                    if child_name in LORA_TARGET_NAMES and isinstance(child, nn.Linear):
                        setattr(parent_mod, child_name, LoRALinear(child, cfg.lora_rank, cfg.lora_alpha))
                        wrapped += 1
        if hasattr(backbone, "norm"):
            for p in backbone.norm.parameters():
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad_(True)
    elif cfg.backbone_mode == "frozen":
        pass

    # Preserve v8 Targeted Neurogenesis reborn parameters regardless of base freeze mode
    for name, p in backbone.named_parameters():
        if name.endswith((".reborn_gate", ".reborn_up", ".reborn_down")):
            p.requires_grad_(True)

    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    total = sum(p.numel() for p in backbone.parameters())
    return {"backbone_total": total, "backbone_trainable": trainable, "lora_modules": wrapped}


# ---------------------------------------------------------------------------
# Building Blocks: RMSNorm, 1D RoPE, SwiGLU, Bidir Block, Looped Dual-Track COMB
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.drop(self.down(F.silu(g) * u))


def compute_1d_rope(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = base ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]  # [S, half]
    freqs = torch.cat([freqs, freqs], dim=-1)  # [S, head_dim]
    return freqs.sin()[None, None, :, :], freqs.cos()[None, None, :, :]


def apply_1d_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D]
    a, b = x.chunk(2, dim=-1)
    rot = torch.cat([-b, a], dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class BidirTransformerBlock(nn.Module):
    """Pre-Norm Bidirectional Self-Attention with QK-RMSNorm, 1D RoPE, and SwiGLU FFN."""

    def __init__(self, dim: int, heads: int, mlp_dim: int, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_dim, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, s, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = apply_1d_rope(self.q_norm(q), sin, cos)
        k = apply_1d_rope(self.k_norm(k), sin, cos)
        attn_mask = None if valid_mask is None else valid_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).reshape(b, s, d)
        x = x + self.drop(self.o_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class LoopedBidirBlock(nn.Module):
    """Arm 2: Weight-shared Looped Bidirectional Block with H_0 anchor re-injection (no step emb)."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.anchor_weight = nn.Parameter(torch.full((cfg.dim,), 0.5))
        self.block = BidirTransformerBlock(cfg.dim, cfg.heads, cfg.mlp_dim, cfg.dropout)
        self.step_gate = nn.Parameter(torch.zeros(cfg.dim))

    def forward_step(
        self,
        h_t: torch.Tensor,
        h_0: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        inp = h_t + self.anchor_weight.to(h_t.dtype) * h_0
        updated = self.block(inp, sin, cos, valid_mask)
        delta = updated - inp
        return h_t + torch.tanh(self.step_gate).to(h_t.dtype) * delta


class NonCommutativeSlotOperatorBank(nn.Module):
    """COMB Non-Commutative Gated-Bilinear Slot Operator Bank.

    For each slot k in {0..K-1}:
      1. Softly routes TWO distinct ordered slot arguments (u_a, u_b) via separate Q_a, Q_b heads
         so swapping A and B strictly changes (u_a, u_b).
      2. Applies M_op asymmetric gated-bilinear operators:
            T_m(u_a, u_b) = W_{m,out}( SiLU(W_{m,a} u_a) * (W_{m,b} u_b) + W_{m,diff}(u_a - u_b) )
      3. Routes across the M_op operators via soft softmax router g_m(m_k, u_a, u_b).
    """

    def __init__(self, dim: int, num_ops: int = 4, op_hidden: int = 512):
        super().__init__()
        self.dim = dim
        self.num_ops = num_ops
        self.op_hidden = op_hidden
        self.norm = RMSNorm(dim)
        # Ordered dual-argument soft routing (non-commutative: Q_a != Q_b)
        self.q_a = nn.Linear(dim, dim, bias=False)
        self.q_b = nn.Linear(dim, dim, bias=False)
        self.k_slot = nn.Linear(dim, dim, bias=False)
        self.q_a_norm = RMSNorm(dim)
        self.q_b_norm = RMSNorm(dim)
        self.k_norm = RMSNorm(dim)

        # Parallel M_op asymmetric operator weights
        self.w_a = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_b = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_diff = nn.Linear(dim, num_ops * op_hidden, bias=False)
        # Per-operator output projection: [M_op, op_hidden, dim]
        self.w_out = nn.Parameter(torch.empty(num_ops, op_hidden, dim))
        nn.init.normal_(self.w_out, std=1.0 / math.sqrt(op_hidden))

        # Soft operator router over [m_k, u_a, u_b]
        self.router = nn.Linear(3 * dim, num_ops, bias=True)
        nn.init.zeros_(self.router.bias)

    def forward(self, slots: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # slots: [B, K, D]
        b, k, d = slots.shape
        x = self.norm(slots)
        ks = self.k_norm(self.k_slot(x))  # [B, K, D]
        qa = self.q_a_norm(self.q_a(x))   # [B, K, D]
        qb = self.q_b_norm(self.q_b(x))   # [B, K, D]

        scale = 1.0 / math.sqrt(d)
        pa = torch.softmax(torch.bmm(qa.float(), ks.float().transpose(1, 2)) * scale, dim=-1).to(x.dtype)
        pb = torch.softmax(torch.bmm(qb.float(), ks.float().transpose(1, 2)) * scale, dim=-1).to(x.dtype)
        u_a = torch.bmm(pa, x)  # [B, K, D]
        u_b = torch.bmm(pb, x)  # [B, K, D]

        # Asymmetric bilinear + difference composition for all M_op operators in parallel
        ha = self.w_a(u_a).view(b, k, self.num_ops, self.op_hidden)
        hb = self.w_b(u_b).view(b, k, self.num_ops, self.op_hidden)
        hd = self.w_diff(u_a - u_b).view(b, k, self.num_ops, self.op_hidden)
        mid = F.silu(ha) * hb + hd  # [B, K, M_op, H]
        # Project each operator back to D: einsum 'bkmh,mhd->bkmd'
        op_out = torch.einsum("bkmh,mhd->bkmd", mid.float(), self.w_out.float()).to(x.dtype)

        router_logits = self.router(torch.cat([x, u_a, u_b], dim=-1)).float()
        op_weights = torch.softmax(router_logits, dim=-1)  # [B, K, M_op]
        delta = (op_out.float() * op_weights.unsqueeze(-1)).sum(dim=2).to(x.dtype)  # [B, K, D]
        return delta, {"p_a": pa.detach(), "p_b": pb.detach(), "op_weights": op_weights.detach()}


class CrossAttention(nn.Module):
    """Multi-head Cross-Attention with QK-RMSNorm."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
        kv_salience: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, nq, d = query.shape
        nkv = kv.shape[1]
        q = self.q_proj(self.norm_q(query)).view(b, nq, self.heads, self.head_dim).transpose(1, 2)
        kv_n = self.norm_kv(kv)
        k = self.k_proj(kv_n).view(b, nkv, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_n).view(b, nkv, self.heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if kv_salience is not None:
            # Salience gate gamma in [0, 1] softly gates both keys and values (COMB Salience-Gated Read)
            g = kv_salience[:, None, :, None].to(k.dtype)
            k = k * g
            v = v * g
        attn_mask = None if kv_mask is None else kv_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).reshape(b, nq, d)
        return self.drop(self.o_proj(out))


class LoopedDualTrackCombBlock(nn.Module):
    """Arm 3 & 4: Stationary Weight-Shared Looped Dual-Track COMB Block.

    Main Track: Token Residual Stream H_t [B, S, D] (anchored to H_0 at every step).
    Aux Track:  Continuous COMB Working-Memory Slots M_t [B, K, D].
    Zero step-index embeddings -> generalizes to unseen test-time depths T in {1..8}.
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.slot_init = nn.Parameter(torch.randn(1, cfg.num_slots, d) * 0.02)
        self.anchor_weight = nn.Parameter(torch.full((d,), 0.5))

        # 1. Token bidirectional context step
        self.token_block = BidirTransformerBlock(d, cfg.heads, cfg.mlp_dim, cfg.dropout)
        self.token_step_gate = nn.Parameter(torch.full((d,), 0.25))

        # 2. COMB Salience-Gated Token -> Slot Read
        self.salience_norm = RMSNorm(d)
        self.salience_head = nn.Linear(d, 1, bias=True)
        nn.init.zeros_(self.salience_head.weight)
        nn.init.constant_(self.salience_head.bias, 1.0)  # start near sigmoid(1.0)=0.73 so signal flows
        self.slot_read = CrossAttention(d, cfg.heads, cfg.dropout)
        self.read_gate = nn.Parameter(torch.full((d,), 0.25))

        # 3. COMB Non-Commutative Gated-Bilinear Slot Operator Bank + Slot FFN
        self.slot_ops = NonCommutativeSlotOperatorBank(d, cfg.num_ops, cfg.op_hidden)
        self.op_gate = nn.Parameter(torch.zeros(d))  # zero-init for smooth stationary residual growth
        self.slot_norm = RMSNorm(d)
        self.slot_ffn = SwiGLU(d, cfg.slot_mlp_dim, cfg.dropout)

        # 4. Slot -> Token Gated Write-Back (zero-init residual gate)
        self.token_writeback = CrossAttention(d, cfg.heads, cfg.dropout)
        self.writeback_gate = nn.Parameter(torch.zeros(d))

    def initial_slots(self, batch_size: int, dtype: torch.dtype) -> torch.Tensor:
        return self.slot_init.expand(batch_size, -1, -1).to(dtype).clone()

    def forward_step(
        self,
        step_idx: int,
        h_t: torch.Tensor,
        h_0: torch.Tensor,
        m_t: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        valid_mask: torch.Tensor | None,
        intervene_slots: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        # 1. Anchor-reinjected bidirectional token update
        inp = h_t + self.anchor_weight.to(h_t.dtype) * h_0
        h_upd = self.token_block(inp, sin, cos, valid_mask)
        h_mid = h_t + torch.tanh(self.token_step_gate).to(h_t.dtype) * (h_upd - inp)

        # 2. Salience-Gated Token -> Slot Read
        gamma = torch.sigmoid(self.salience_head(self.salience_norm(h_mid)).squeeze(-1).float())
        if valid_mask is not None:
            gamma = gamma * valid_mask.float()
        m_read = m_t + torch.tanh(self.read_gate).to(m_t.dtype) * self.slot_read(
            m_t, h_mid, kv_mask=valid_mask, kv_salience=gamma
        )

        # 3. Non-Commutative Slot Operator Bank + Slot FFN
        op_delta, op_diag = self.slot_ops(m_read)
        m_next = m_read + torch.tanh(self.op_gate).to(m_read.dtype) * op_delta
        m_next = m_next + self.slot_ffn(self.slot_norm(m_next))

        # Optional COMB causal intervention hook: do(slot_k <- v)
        if intervene_slots is not None:
            m_next = intervene_slots(step_idx, m_next, gamma)

        # 4. Slot -> Token Gated Write-Back (flows into both nouns AND the 7-token chat suffix)
        wb = self.token_writeback(h_mid, m_next, kv_mask=None, kv_salience=None)
        h_next = h_mid + torch.tanh(self.writeback_gate).to(h_mid.dtype) * wb

        # Detached convergence diagnostic (zero bottleneck pollution)
        with torch.no_grad():
            diff_n = (h_next.float() - h_t.float()).norm(dim=-1)
            base_n = h_t.float().norm(dim=-1).clamp_min(1e-6)
            if valid_mask is not None:
                rel_delta = (diff_n * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)
                rel_delta = rel_delta / (
                    (base_n * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)
                ).clamp_min(1e-6)
            else:
                rel_delta = (diff_n / base_n).mean()

        diag = {
            "rel_delta": float(rel_delta.item()),
            "salience_mean": float(
                (gamma.sum() / valid_mask.float().sum().clamp_min(1.0)).item()
                if valid_mask is not None
                else gamma.mean().item()
            ),
            **op_diag,
        }
        return h_next, m_next, gamma, diag


# ---------------------------------------------------------------------------
# v2 Keep-24L Blocks: Zero-Init Residual Bidir & LocalxGlobal Sink-Slot COMB-v2
# ---------------------------------------------------------------------------


class ZeroInitResidualBidirBlock(nn.Module):
    """Bidirectional QK-Norm Transformer block with zero-initialized residual gates.
    Starts as an exact identity map on top of intact pretrained L0-L23!
    """

    def __init__(self, dim: int, heads: int, mlp_dim: int, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.attn_gate = nn.Parameter(torch.zeros(dim))
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_dim, dropout=dropout)
        self.ffn_gate = nn.Parameter(torch.zeros(dim))
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, s, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = apply_1d_rope(self.q_norm(q), sin, cos)
        k = apply_1d_rope(self.k_norm(k), sin, cos)
        attn_mask = None if valid_mask is None else valid_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).reshape(b, s, d)
        x = x + torch.tanh(self.attn_gate).to(x.dtype) * self.drop(self.o_proj(out))
        x = x + torch.tanh(self.ffn_gate).to(x.dtype) * self.ffn(self.norm2(x))
        return x


class ZeroInitAntiCausalBridge(nn.Module):
    """v6 Innovation 1: Lightweight Interleaved Anti-Causal Lookahead Bridge.

    Inserted after Qwen3.5's internal Full-Attention layers (3, 7, 11, 15, 19) to break
    strict left-to-right causality INSIDE the 24-layer backbone:
      - Bottleneck projection `bridge_dim = dim // 2` (~1.3-1.9% total params for all 5 bridges).
      - Inclusive upper-triangular anti-causal attention (`j >= i`): every token can peek at
        future layout directives, reversed anaphora, and trailing color/banner instructions
        20 layers earlier while the remaining GDN + Full-Attn layers plan global composition.
      - ControlNet-style exact zero-init on `o_proj.weight` (NO multiplicative `tanh(0)`
        saddle per Theorem 6B -> exact 0 step-0 shock, zero Theorem-8 forgetting, non-zero
        gradient immediately from step 1!).
      - Pad-safe diagonal fallback prevents softmax NaN on padded rows and strictly masks
        padded outputs to zero.
    """

    def __init__(self, dim: int, heads: int, bridge_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        bdim = int(bridge_dim) if bridge_dim > 0 else max(dim // 2, 2)
        bheads = max(1, heads // 2)
        while bheads > 1 and bdim % (2 * bheads) != 0:
            bheads -= 1
        if bdim % (2 * bheads) != 0:
            raise ValueError(f"bridge_dim={bdim} must be divisible by 2 * bridge_heads={2 * bheads}")
        self.dim = dim
        self.bridge_dim = bdim
        self.heads = bheads
        self.head_dim = bdim // bheads
        self.norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * bdim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(bdim, dim, bias=False)
        # ControlNet exact zero-init: zero perturbation at step 0, immediate gradient at step 1!
        nn.init.zeros_(self.o_proj.weight)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        sin, cos = compute_1d_rope(s, self.head_dim, x.device)
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, s, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = apply_1d_rope(self.q_norm(q), sin, cos)
        k = apply_1d_rope(self.k_norm(k), sin, cos)

        # Inclusive anti-causal mask (j >= i) with diagonal self-fallback so pad rows never NaN
        triu = torch.triu(torch.ones((s, s), device=x.device, dtype=torch.bool))
        if valid_mask is not None:
            vm = valid_mask.bool()
            diag = torch.eye(s, device=x.device, dtype=torch.bool)
            allowed = (triu[None, :, :] & vm[:, None, :]) | diag[None, :, :]
            attn_mask = allowed[:, None, :, :]
        else:
            attn_mask = triu[None, None, :, :]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).reshape(b, s, self.bridge_dim)
        delta = self.drop(self.o_proj(out))
        if valid_mask is not None:
            delta = delta * valid_mask.bool().unsqueeze(-1).to(delta.dtype)
        return x + delta


class TimestepConditionAdapter(nn.Module):
    """v7 MOSS-DiT Innovation #4b: Lightweight Zero-Init Timestep-Aware Dual-Phase Adapter.

    Enables a single text encoder to emit timestep-specialized conditioning `c(t)`:
        c(t) = c_0 + gamma(t) * delta_c(h)
    where `delta_c(h)` is ControlNet zero-initialized (`o_proj = 0`) and `gamma(t)` starts
    near `+0.5` (NO Theorem-6B double-zero saddle!):
      - At high-noise layout steps (`t in [1000, 550]`), activates canonical spatial layout signal.
      - At low-noise detail steps (`t in [500, 0]`), preserves crisp photorealism & typography.
      - At step 0 (or when `t=None`), perturbation is exact 0.000 (100% drop-in compatible!).
    """

    def __init__(self, dim: int, out_dim: int = 4096, bottleneck: int = 256, freq_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.freq_dim = freq_dim
        self.norm = RMSNorm(dim)
        self.down = nn.Linear(dim, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, out_dim, bias=False)
        nn.init.zeros_(self.up.weight)

        self.t_fc1 = nn.Linear(freq_dim, 128)
        self.t_fc2 = nn.Linear(128, out_dim)
        nn.init.normal_(self.t_fc2.weight, std=0.01)
        # Initialize bias to atanh(0.5) ~ 0.549 so gamma(t) ~ +0.5 at init (immediate grad to `up`!)
        nn.init.constant_(self.t_fc2.bias, 0.5493)

    def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(self.norm(h)))).float()

    def compute_gamma(self, t_val: float | torch.Tensor, device: torch.device) -> torch.Tensor:
        t_tensor = torch.as_tensor(t_val, device=device, dtype=torch.float32).reshape(-1)
        half = self.freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
        phase = t_tensor[:, None] * freq[None, :]
        emb = torch.cat([phase.cos(), phase.sin()], dim=-1)  # [N, freq_dim]
        g = torch.tanh(self.t_fc2(F.silu(self.t_fc1(emb))))  # [N, out_dim]
        return g.squeeze(0) if g.shape[0] == 1 else g

    def apply_timestep(
        self, pred_base: torch.Tensor, delta_c: torch.Tensor, t_val: float | torch.Tensor
    ) -> torch.Tensor:
        g = self.compute_gamma(t_val, pred_base.device)
        if g.ndim == 1:
            g = g[None, None, :]
        elif g.ndim == 2:
            g = g[:, None, :]
        return pred_base.float() + g * delta_c.float()


class CompetitiveSinkSlotRead(nn.Module):
    """Slot-Attention competitive token->slot binding with a dedicated SINK slot.

    Every valid token distributes unit mass across {K active slots + 1 SINK slot} via
    softmax over the slot axis (dim=1):
      - Background/filler tokens dump mass into the SINK slot (never enters operators or writeback).
      - Entity/attribute/layout tokens compete into distinct active slots (zero L1 collapse!).
      - Computes exact normalized sentence position centroids p_k in [0, 1] per active slot.
    """

    def __init__(self, dim: int, num_slots: int = 12):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.norm_s = RMSNorm(dim)
        self.norm_t = RMSNorm(dim)
        self.q_slot = nn.Linear(dim, dim, bias=False)
        self.k_tok = nn.Linear(dim, dim, bias=False)
        self.v_tok = nn.Linear(dim, dim, bias=False)
        self.o_slot = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(dim)
        self.k_norm = RMSNorm(dim)
        # Learnable logit scale (temperature) initialized to sqrt(dim) ~ 1.0 after RMSNorm
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))

    def forward(
        self,
        active_slots: torch.Tensor,
        sink_slot: torch.Tensor,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # active_slots: [B, K, D], sink_slot: [B, 1, D], tokens: [B, S, D], valid_mask: [B, S]
        b, k, d = active_slots.shape
        s = tokens.shape[1]
        all_slots = torch.cat([active_slots, sink_slot], dim=1)  # [B, K+1, D]

        q = self.q_norm(self.q_slot(self.norm_s(all_slots)))  # [B, K+1, D]
        tn = self.norm_t(tokens)
        kt = self.k_norm(self.k_tok(tn))  # [B, S, D]
        vt = self.v_tok(tn)               # [B, S, D]

        scale = self.logit_scale.exp().clamp(1.0, 32.0) / math.sqrt(d)
        logits = torch.bmm(q.float(), kt.float().transpose(1, 2)) * scale  # [B, K+1, S]
        # Competitive softmax ACROSS SLOTS (dim=1): every token sums to 1 over {Slot 0..K-1, SINK}
        assign_all = torch.softmax(logits, dim=1) * valid_mask[:, None, :].float()  # [B, K+1, S]

        active_assign = assign_all[:, :k, :]  # [B, K, S]
        sink_assign = assign_all[:, k:, :]    # [B, 1, S]
        sink_mass = sink_assign.sum() / valid_mask.float().sum().clamp_min(1.0)

        # Weighted mean per active slot over tokens it claimed
        denom = active_assign.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # [B, K, 1]
        read_weights = active_assign / denom  # [B, K, S]
        slot_in = self.o_slot(torch.bmm(read_weights.to(vt.dtype), vt))  # [B, K, D]

        # Exact normalized sentence position centroid p_k in [0, 1] for each active slot
        lengths = valid_mask.float().sum(dim=1, keepdim=True).clamp_min(2.0)  # [B, 1]
        pos = torch.arange(s, device=tokens.device, dtype=torch.float32)[None, :] / (lengths - 1.0)
        pos = pos.clamp(0.0, 1.0) * valid_mask.float()  # [B, S]
        centroids = (read_weights * pos[:, None, :]).sum(dim=-1)  # [B, K]
        return slot_in, active_assign, centroids, sink_mass, sink_assign.squeeze(1)


class PositionAwareNonCommutativeSlotBank(nn.Module):
    """Non-Commutative Gated-Bilinear Slot Operator Bank with explicit relative sentence order.

    Injects each slot's sentence centroid p_k into slot features AND injects pairwise relative
    order (p_a - p_b) directly into the two distinct ordered pointer logits (Q_a, Q_b),
    explicitly empowering discourse-order reasoning ("first group on top" vs "A on top").
    """

    def __init__(self, dim: int, num_ops: int = 4, op_hidden: int = 384, pos_bands: int = 16):
        super().__init__()
        self.dim = dim
        self.num_ops = num_ops
        self.op_hidden = op_hidden
        self.pos_bands = pos_bands
        self.register_buffer(
            "pos_freq",
            torch.exp(torch.linspace(0.0, math.log(16.0), pos_bands, dtype=torch.float32)) * math.pi,
        )
        self.pos_proj = nn.Linear(2 * pos_bands, dim, bias=False)
        nn.init.normal_(self.pos_proj.weight, std=0.02)

        self.norm = RMSNorm(dim)
        self.q_a = nn.Linear(dim, dim, bias=False)
        self.q_b = nn.Linear(dim, dim, bias=False)
        self.k_slot = nn.Linear(dim, dim, bias=False)
        self.q_a_norm = RMSNorm(dim)
        self.q_b_norm = RMSNorm(dim)
        self.k_norm = RMSNorm(dim)

        # Asymmetric relative-order attention bias MLPs for pointer A vs pointer B
        self.order_bias_a = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        self.order_bias_b = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.order_bias_a[-1].weight)
        nn.init.zeros_(self.order_bias_a[-1].bias)
        nn.init.zeros_(self.order_bias_b[-1].weight)
        nn.init.zeros_(self.order_bias_b[-1].bias)

        self.w_a = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_b = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_diff = nn.Linear(dim, num_ops * op_hidden, bias=False)
        self.w_out = nn.Parameter(torch.empty(num_ops, op_hidden, dim))
        nn.init.normal_(self.w_out, std=1.0 / math.sqrt(op_hidden))

        self.router = nn.Linear(3 * dim, num_ops, bias=True)
        nn.init.zeros_(self.router.bias)

    def forward(
        self, slots: torch.Tensor, centroids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # slots: [B, K, D], centroids: [B, K] in [0, 1]
        b, k, d = slots.shape
        phase = centroids.float().unsqueeze(-1) * self.pos_freq[None, None, :]  # [B, K, B_p]
        p_emb = self.pos_proj(torch.cat([phase.sin(), phase.cos()], dim=-1).to(slots.dtype))
        x = self.norm(slots) + p_emb

        ks = self.k_norm(self.k_slot(x))
        qa = self.q_a_norm(self.q_a(x))
        qb = self.q_b_norm(self.q_b(x))

        # Pairwise relative sentence order delta_p[i, j] = p_i - p_j in [-1, 1]
        dp = centroids.float()[:, :, None] - centroids.float()[:, None, :]  # [B, K, K]
        ord_feat = torch.stack([dp, dp.abs(), torch.tanh(4.0 * dp)], dim=-1).to(slots.dtype)
        ba = self.order_bias_a(ord_feat).squeeze(-1).float()  # [B, K, K]
        bb = self.order_bias_b(ord_feat).squeeze(-1).float()  # [B, K, K]

        scale = 1.0 / math.sqrt(d)
        pa = torch.softmax(torch.bmm(qa.float(), ks.float().transpose(1, 2)) * scale + ba, dim=-1).to(x.dtype)
        pb = torch.softmax(torch.bmm(qb.float(), ks.float().transpose(1, 2)) * scale + bb, dim=-1).to(x.dtype)
        u_a = torch.bmm(pa, x)
        u_b = torch.bmm(pb, x)

        ha = self.w_a(u_a).view(b, k, self.num_ops, self.op_hidden)
        hb = self.w_b(u_b).view(b, k, self.num_ops, self.op_hidden)
        hd = self.w_diff(u_a - u_b).view(b, k, self.num_ops, self.op_hidden)
        mid = F.silu(ha) * hb + hd
        op_out = torch.einsum("bkmh,mhd->bkmd", mid.float(), self.w_out.float()).to(x.dtype)

        op_weights = torch.softmax(self.router(torch.cat([x, u_a, u_b], dim=-1)).float(), dim=-1)
        delta = (op_out.float() * op_weights.unsqueeze(-1)).sum(dim=2).to(x.dtype)
        return delta, {"op_weights": op_weights.detach()}


class OwnershipGuidedWriteBack(nn.Module):
    """Multi-head QK-Norm Cross-Attention writing active COMB slots back to tokens.

    - Body tokens (`role == 0`) receive an ownership logit bias `scale * log(A^T + 1e-4)` so
      resolved slot bindings return sharply to the exact entity tokens claimed by each slot.
    - Template / 7-token chat suffix tokens (`role != 0`) receive zero ownership bias so they
      freely aggregate across ALL K active slots (never SINK).
    """

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ownership_scale = nn.Parameter(torch.tensor(0.5))
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        slots: torch.Tensor,
        active_assign: torch.Tensor,
        role_ids: torch.Tensor,
    ) -> torch.Tensor:
        # tokens: [B, S, D], slots: [B, K, D], active_assign: [B, K, S], role_ids: [B, S]
        b, s, d = tokens.shape
        k = slots.shape[1]
        q = self.q_norm(self.q_proj(self.norm_q(tokens)).view(b, s, self.heads, self.head_dim).transpose(1, 2))
        sn = self.norm_kv(slots)
        ks = self.k_norm(self.k_proj(sn).view(b, k, self.heads, self.head_dim).transpose(1, 2))
        vs = self.v_proj(sn).view(b, k, self.heads, self.head_dim).transpose(1, 2)

        # Ownership bias on body tokens only: [B, 1, S, K]
        is_body = (role_ids == 0).float()[:, :, None]  # [B, S, 1]
        own_log = torch.log(active_assign.transpose(1, 2).float().clamp_min(1e-4))  # [B, S, K]
        bias = (self.ownership_scale.float().clamp(-2.0, 4.0) * own_log * is_body)[:, None, :, :].to(q.dtype)

        out = F.scaled_dot_product_attention(q, ks, vs, attn_mask=bias, is_causal=False)
        out = out.transpose(1, 2).reshape(b, s, d)
        return self.drop(self.o_proj(out))


class StateContractionGate(nn.Module):
    """Low-rank state-dependent contraction gate alpha_t = sigmoid(MLP([h, delta])) in (0, 1).
    Initialized with bias = -1.5 (sigmoid ~ 0.18 > 0) so slot gradients flow from step 1
    while smoothly damping updates at larger T to prevent fixed-point overshoot.
    """

    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.norm = RMSNorm(2 * dim)
        self.fc1 = nn.Linear(2 * dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.constant_(self.fc2.bias, -1.5)

    def forward(self, h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        z = self.norm(torch.cat([h, delta], dim=-1))
        return torch.sigmoid(self.fc2(F.silu(self.fc1(z))).float()).to(h.dtype)


class LoopedCombV2Block(nn.Module):
    """COMB-v2: Local-Token x Global Position-Aware Competitive Sink-Slot Looped Block (~30.6M).

    Fixes all 4 measured bottlenecks of v1 COMB:
      1. Runs on top of INTACT L0-L23 (never amputates pretrained top layers).
      2. ZERO global token self-attention bypass: Token track has ONLY local Conv1d(k=5) + SwiGLU,
         forcing ALL long-range bidirectional / layout / binding / suffix routing through COMB slots!
      3. Competitive Softmax-over-Slots + dedicated SINK slot (replaces naked L1 -> zero collapse).
      4. Explicit sentence position centroids + pairwise relative order in non-commutative slot
         operators + ownership-guided write-back + state-dependent contraction gate!
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        # K active slots + 1 dedicated SINK slot (non-zero init avoids 40x RMSNorm(0) step-1 grad spike!)
        self.slot_init = nn.Parameter(torch.randn(1, cfg.num_slots, d) * 0.05)
        self.sink_init = nn.Parameter(torch.randn(1, 1, d) * 0.05)
        self.anchor_weight = nn.Parameter(torch.full((d,), 0.4))

        # 1. Strictly LOCAL token track (k=5 depthwise conv + SwiGLU, NO global self-attention!)
        self.local_norm1 = RMSNorm(d)
        self.local_conv = nn.Conv1d(
            d, d, kernel_size=cfg.conv_kernel, padding=cfg.conv_kernel // 2, groups=d, bias=True
        )
        nn.init.zeros_(self.local_conv.bias)
        self.local_norm2 = RMSNorm(d)
        self.local_ffn = SwiGLU(d, cfg.local_mlp_dim, cfg.dropout)
        self.local_gate = nn.Parameter(torch.full((d,), 0.15))

        # 2. Competitive Sink-Slot Read
        self.slot_read = CompetitiveSinkSlotRead(d, cfg.num_slots)
        self.read_gate = nn.Parameter(torch.full((d,), 0.25))

        # 3. Position-Aware Non-Commutative Slot Operator Bank + Slot FFN
        self.slot_ops = PositionAwareNonCommutativeSlotBank(d, cfg.num_ops, cfg.op_hidden)
        self.op_gate = nn.Parameter(torch.full((d,), 0.20))
        self.slot_norm = RMSNorm(d)
        self.slot_ffn = SwiGLU(d, cfg.slot_mlp_dim, cfg.dropout)

        # 4. Ownership-Guided Write-Back + State-Dependent Contraction Gate (non-zero init ~ 0.18!)
        self.writeback = OwnershipGuidedWriteBack(d, cfg.heads, cfg.dropout)
        self.contraction_gate = StateContractionGate(d, hidden=64)

    def initial_slots(self, batch_size: int, dtype: torch.dtype) -> torch.Tensor:
        return self.slot_init.expand(batch_size, -1, -1).to(dtype).clone()

    def forward_step(
        self,
        step_idx: int,
        h_t: torch.Tensor,
        h_0: torch.Tensor,
        m_t: torch.Tensor,
        valid_mask: torch.Tensor,
        role_ids: torch.Tensor,
        intervene_slots: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        # 1. Anchor-reinjected LOCAL token refinement (masked depthwise Conv1d k=5 + SwiGLU)
        x_in = h_t + self.anchor_weight.to(h_t.dtype) * h_0
        vm = valid_mask[:, :, None].to(x_in.dtype)
        x_c = self.local_norm1(x_in) * vm
        conv_out = self.local_conv(x_c.transpose(1, 2)).transpose(1, 2) * vm
        ffn_out = self.local_ffn(self.local_norm2(x_in)) * vm
        h_loc = h_t + torch.tanh(self.local_gate).to(h_t.dtype) * (conv_out + ffn_out)

        # 2. Competitive Token -> {K active slots + 1 SINK} Binding
        sink = self.sink_init.expand(h_t.shape[0], -1, -1).to(m_t.dtype)
        slot_in, active_assign, centroids, sink_mass, _sink_assign = self.slot_read(
            m_t, sink, h_loc, valid_mask
        )
        m_read = m_t + torch.tanh(self.read_gate).to(m_t.dtype) * slot_in

        # 3. Position-Aware Non-Commutative Slot Reasoning + Slot FFN
        op_delta, op_diag = self.slot_ops(m_read, centroids)
        m_next = m_read + torch.tanh(self.op_gate).to(m_read.dtype) * op_delta
        m_next = m_next + self.slot_ffn(self.slot_norm(m_next))

        # Optional COMB causal intervention hook: do(slot <- v)
        if intervene_slots is not None:
            m_next = intervene_slots(step_idx, m_next, active_assign)

        # 4. Ownership-Guided Body Write-Back + Global Suffix Aggregation + Contraction Gate
        wb_delta = self.writeback(h_loc, m_next, active_assign, role_ids)
        alpha = self.contraction_gate(h_loc, wb_delta)
        h_next = h_loc + alpha * wb_delta

        # Slot cosine-orthogonality diversity penalty (encourages K slots to stay distinct)
        m_unit = F.normalize(m_next.float(), dim=-1)
        gram = torch.bmm(m_unit, m_unit.transpose(1, 2))  # [B, K, K]
        k = m_next.shape[1]
        off_diag = gram - torch.eye(k, device=gram.device)[None, :, :]
        slot_div = off_diag.square().sum(dim=(1, 2)).mean() / max(k * (k - 1), 1)

        # Differentiable fixed-point contraction norm ||h_next - h_t||^2 / ||h_t||^2
        diff_sq = (h_next.float() - h_t.float()).square().mean(dim=-1)
        base_sq = h_t.float().square().mean(dim=-1).clamp_min(1e-6)
        fp_ratio = ((diff_sq / base_sq) * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)

        with torch.no_grad():
            rel_delta = float(fp_ratio.sqrt().item())
            alpha_mean = float(
                (alpha.float().mean(dim=-1) * valid_mask.float()).sum().item()
                / valid_mask.float().sum().clamp_min(1.0).item()
            )
            active_frac = float(
                active_assign.sum().item() / valid_mask.float().sum().clamp_min(1.0).item()
            )
        diag = {
            "rel_delta": rel_delta,
            "sink_mass": float(sink_mass.detach().item()),
            "active_mass": active_frac,
            "alpha_mean": alpha_mean,
            "slot_div": float(slot_div.detach().item()),
            **op_diag,
        }
        return h_next, m_next, slot_div, fp_ratio, diag


# ---------------------------------------------------------------------------
# v3 Blocks: Full-Attention Feature Pyramid Tap & Role-Decoupled COMB-v3
# ---------------------------------------------------------------------------


class FullAttnPyramidTap(nn.Module):
    """Zero-init gated fusion of upper Full-Attention checkpoints (L11, L15, L19) + final L23.

    Restores sharp mid/upper lexical, numeral, and color representations before LM-head
    rotation at L23, starting as an exact identity map (`pyramid_gate = 0`).
    """

    def __init__(self, dim: int, num_taps: int = 4):
        super().__init__()
        self.num_taps = num_taps
        self.tap_norms = nn.ModuleList([RMSNorm(dim) for _ in range(num_taps)])
        self.tap_logits = nn.Parameter(torch.zeros(num_taps))
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)
        self.pyramid_gate = nn.Parameter(torch.zeros(dim))

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        if len(taps) != self.num_taps:
            raise ValueError(f"Expected {self.num_taps} pyramid taps, got {len(taps)}")
        h_last = taps[-1]
        weights = torch.softmax(self.tap_logits.float(), dim=0).to(h_last.dtype)
        fused = sum(weights[i] * self.tap_norms[i](taps[i].to(h_last.dtype)) for i in range(self.num_taps))
        return h_last + torch.tanh(self.pyramid_gate).to(h_last.dtype) * self.proj(fused)


class LoopedCombV3Block(nn.Module):
    """COMB-v3: Zero-Init Local Conv(k=5) + Stabilized SINK Band + Role-Decoupled Ownership Write-Back.

    Incorporates Round-1 first-principles + DPI findings over COMB-v2:
      1. Strictly local `Conv1d(k=5)` + `SwiGLU` with ZERO-INIT `local_gate` (no step-1 CJK drift
         shock, and strictly NO looped `W=16` window that would expand to 64 tokens across T=4!).
      2. Non-zero `sink_init` (`randn * 0.05`) + gentle SINK band hinge `[0.20, 0.70]`.
      3. Role-decoupled contraction gates:
         - Body tokens (`role == 0`): `alpha_body * (1 - sink_assign_i)` so filler tokens routed to
           SINK receive ~0 write-back while active entity/layout tokens get sharp ownership write-back.
         - Chat suffix tokens (`role >= 4`): dedicated `alpha_suffix` aggregating freely across all K
           active slots without sink dampening.
         - Prefix tokens (`role 1..3`): unperturbed.
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.slot_init = nn.Parameter(torch.randn(1, cfg.num_slots, d) * 0.05)
        self.sink_init = nn.Parameter(torch.randn(1, 1, d) * 0.05)
        self.anchor_weight = nn.Parameter(torch.full((d,), 0.4))

        # 1. Strictly LOCAL token track (zero-init local_gate -> exact identity at step 0!)
        self.local_norm1 = RMSNorm(d)
        self.local_conv = nn.Conv1d(
            d, d, kernel_size=cfg.conv_kernel, padding=cfg.conv_kernel // 2, groups=d, bias=True
        )
        nn.init.zeros_(self.local_conv.bias)
        self.local_norm2 = RMSNorm(d)
        self.local_ffn = SwiGLU(d, cfg.local_mlp_dim, cfg.dropout)
        self.local_gate = nn.Parameter(torch.zeros(d))

        # 2. Competitive Sink-Slot Read
        self.slot_read = CompetitiveSinkSlotRead(d, cfg.num_slots)
        self.read_gate = nn.Parameter(torch.full((d,), 0.25))

        # 3. Position-Aware Non-Commutative Slot Reasoning + Slot FFN
        self.slot_ops = PositionAwareNonCommutativeSlotBank(d, cfg.num_ops, cfg.op_hidden)
        self.op_gate = nn.Parameter(torch.full((d,), 0.20))
        self.slot_norm = RMSNorm(d)
        self.slot_ffn = SwiGLU(d, cfg.slot_mlp_dim, cfg.dropout)

        # 4. Ungated Ownership-Masked Write-Back with ControlNet-style Zero-Init o_proj
        #    (Theorem 6B fundamental fix: removes multiplicative scalar gate saddle `g * o_proj`
        #     so step 0 is exact identity AND step 0 gets full 1.0x 1st-order dL/do_proj gradient!)
        self.writeback = OwnershipGuidedWriteBack(d, cfg.heads, cfg.dropout)
        nn.init.zeros_(self.writeback.o_proj.weight)

    def initial_slots(self, batch_size: int, dtype: torch.dtype) -> torch.Tensor:
        return self.slot_init.expand(batch_size, -1, -1).to(dtype).clone()

    def forward_step(
        self,
        step_idx: int,
        h_t: torch.Tensor,
        h_0: torch.Tensor,
        m_t: torch.Tensor,
        valid_mask: torch.Tensor,
        role_ids: torch.Tensor,
        intervene_slots: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        # 1. Anchor-reinjected LOCAL token refinement (strictly k=5, zero-init residual gate)
        x_in = h_t + self.anchor_weight.to(h_t.dtype) * h_0
        vm = valid_mask[:, :, None].to(x_in.dtype)
        x_c = self.local_norm1(x_in) * vm
        conv_out = self.local_conv(x_c.transpose(1, 2)).transpose(1, 2) * vm
        ffn_out = self.local_ffn(self.local_norm2(x_in)) * vm
        h_loc = h_t + torch.tanh(self.local_gate).to(h_t.dtype) * (conv_out + ffn_out)

        # 2. Competitive Token -> {K active slots + 1 SINK} Binding
        sink = self.sink_init.expand(h_t.shape[0], -1, -1).to(m_t.dtype)
        slot_in, active_assign, centroids, sink_mass, sink_assign = self.slot_read(
            m_t, sink, h_loc, valid_mask
        )
        m_read = m_t + torch.tanh(self.read_gate).to(m_t.dtype) * slot_in

        # 3. Position-Aware Non-Commutative Slot Reasoning + Slot FFN
        op_delta, op_diag = self.slot_ops(m_read, centroids)
        m_next = m_read + torch.tanh(self.op_gate).to(m_read.dtype) * op_delta
        m_next = m_next + self.slot_ffn(self.slot_norm(m_next))

        # Optional COMB causal intervention hook: do(slot <- v)
        if intervene_slots is not None:
            m_next = intervene_slots(step_idx, m_next, active_assign)

        # 4. Ungated Ownership-Masked Write-Back (ControlNet-style zero-init o_proj, Theorem 6B)
        wb_delta = self.writeback(h_loc, m_next, active_assign, role_ids)
        is_body = ((role_ids == 0) & valid_mask).unsqueeze(-1).to(h_loc.dtype)
        is_suffix = ((role_ids >= 4) & valid_mask).unsqueeze(-1).to(h_loc.dtype)
        # Body write-back attenuated smoothly by (1 - sink_assign) so SINK filler tokens stay untouched;
        # chat suffix tokens freely aggregate all K active slots with scale 1.0!
        active_tok_mass = (1.0 - sink_assign).clamp(0.0, 1.0).unsqueeze(-1).to(h_loc.dtype)
        wb_scale = is_body * active_tok_mass + is_suffix
        eff_wb = wb_scale * wb_delta
        h_next = h_loc + eff_wb

        # Slot cosine-orthogonality diversity penalty
        m_unit = F.normalize(m_next.float(), dim=-1)
        gram = torch.bmm(m_unit, m_unit.transpose(1, 2))
        k = m_next.shape[1]
        off_diag = gram - torch.eye(k, device=gram.device)[None, :, :]
        slot_div = off_diag.square().sum(dim=(1, 2)).mean() / max(k * (k - 1), 1)

        # Stabilized SINK mass band hinge [0.20, 0.70]
        sink_band = F.relu(0.20 - sink_mass) + F.relu(sink_mass - 0.70)

        # Differentiable fixed-point contraction norm
        diff_sq = (h_next.float() - h_t.float()).square().mean(dim=-1)
        base_sq = h_t.float().square().mean(dim=-1).clamp_min(1e-6)
        fp_ratio = ((diff_sq / base_sq) * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)

        with torch.no_grad():
            rel_delta = float(fp_ratio.sqrt().item())
            # True gauge-invariant physical relative write-back norms ||eff_wb|| / (||h_loc|| + 1e-6)
            rel_wb = eff_wb.float().norm(dim=-1) / (h_loc.float().norm(dim=-1) + 1e-6)
            body_m = ((role_ids == 0) & valid_mask).float()
            suf_m = ((role_ids >= 4) & valid_mask).float()
            alpha_body_mean = float(
                (rel_wb * body_m).sum().item() / body_m.sum().clamp_min(1.0).item()
            )
            alpha_suf_mean = float(
                (rel_wb * suf_m).sum().item() / suf_m.sum().clamp_min(1.0).item()
            )
            alpha_mean = float(
                (rel_wb * valid_mask.float()).sum().item()
                / valid_mask.float().sum().clamp_min(1.0).item()
            )
            active_frac = float(
                active_assign.sum().item() / valid_mask.float().sum().clamp_min(1.0).item()
            )
        diag = {
            "rel_delta": rel_delta,
            "sink_mass": float(sink_mass.detach().item()),
            "active_mass": active_frac,
            "alpha_mean": alpha_mean,
            "alpha_body": alpha_body_mean,
            "alpha_suffix": alpha_suf_mean,
            "slot_div": float(slot_div.detach().item()),
            **op_diag,
        }
        return h_next, m_next, slot_div, fp_ratio, sink_band, diag


class ProjectionReadout(nn.Module):
    """Role-conditioned RMSNorm + SwiGLU projection from 1024 -> 4096 with teacher role priors."""

    def __init__(self, dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.register_buffer("role_mean", torch.zeros(11, out_dim))
        self.register_buffer("role_scale", torch.ones(11, 1))
        self.role_emb = nn.Embedding(11, dim)
        nn.init.normal_(self.role_emb.weight, std=0.02)
        self.norm = RMSNorm(dim)
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, out_dim, bias=True)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor, role_ids: torch.Tensor) -> torch.Tensor:
        x = self.norm(h + self.role_emb(role_ids).to(h.dtype))
        g, u = self.gate_up(x).chunk(2, dim=-1)
        pred = self.out(F.silu(g) * u).float()
        return self.role_mean[role_ids].float() + pred * self.role_scale[role_ids].float()

    @torch.no_grad()
    def fit_role_priors(self, teacher_states: torch.Tensor, role_ids: torch.Tensor, valid: torch.Tensor) -> None:
        """Fit role means & RMS scales on training tokens ONLY."""
        y = teacher_states.float()
        r = role_ids
        m = valid.bool()
        flat_y = y[m]
        flat_r = r[m]
        mean = torch.zeros_like(self.role_mean, dtype=torch.float64)
        scale = torch.ones_like(self.role_scale, dtype=torch.float64)
        for rid in range(11):
            sel = flat_r == rid
            if sel.any():
                sub = flat_y[sel].double()
                mu = sub.mean(dim=0)
                var = (sub - mu).square().mean().clamp_min(1e-4)
                mean[rid] = mu
                scale[rid, 0] = var.sqrt()
        self.role_mean.copy_(mean.float())
        self.role_scale.copy_(scale.float())


# ---------------------------------------------------------------------------
# Full Model Wrapper: Qwen3.5-0.8B Text Backbone + Selected Arm Head
# ---------------------------------------------------------------------------


def load_qwen_text_backbone(
    backbone: str = "qwen35_08b",
    keep_layers: int = 24,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = False,
) -> nn.Module:
    """Load ONLY the text language model from Qwen/Qwen3.5-0.8B or Qwen/Qwen3.5-2B
    (dropping vision & MTP towers) and optionally prune layers above `keep_layers`.
    """
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, Qwen3_5TextModel

    if backbone not in BACKBONE_SPECS:
        raise ValueError(f"Unknown backbone: {backbone}. Expected one of {VALID_BACKBONES}")
    spec = BACKBONE_SPECS[backbone]
    repo = spec["repo"]
    rev = spec["revision"]

    cfg_path = hf_hub_download(repo, "config.json", revision=rev, local_files_only=local_files_only)
    raw_cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    full_cfg = AutoConfig.from_pretrained(repo, revision=rev, local_files_only=local_files_only)
    text_cfg = full_cfg.text_config
    assert (
        text_cfg.hidden_size == spec["dim"] and text_cfg.num_hidden_layers == spec["num_layers"]
    ), f"Unexpected config for {backbone}: dim={text_cfg.hidden_size}, layers={text_cfg.num_hidden_layers}"
    if not 1 <= keep_layers <= spec["num_layers"]:
        raise ValueError(f"keep_layers must be in [1, {spec['num_layers']}], got {keep_layers}")

    # Trim config BEFORE instantiating to avoid allocating dropped layers!
    text_cfg.num_hidden_layers = keep_layers
    text_cfg.layer_types = list(raw_cfg["text_config"]["layer_types"][:keep_layers])
    model = Qwen3_5TextModel(text_cfg)

    # Resolve language_model shard(s) via index.json (handles both 1-shard and multi-shard repos cleanly)
    prefix = "model.language_model."
    idx_path = hf_hub_download(
        repo, "model.safetensors.index.json", revision=rev, local_files_only=local_files_only
    )
    weight_map = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    needed_shards = sorted({fname for k, fname in weight_map.items() if k.startswith(prefix)})

    text_sd: dict[str, torch.Tensor] = {}
    for shard_name in needed_shards:
        weight_file = hf_hub_download(
            repo, shard_name, revision=rev, local_files_only=local_files_only
        )
        raw_sd = load_file(weight_file, device="cpu")
        for k, v in raw_sd.items():
            if not k.startswith(prefix):
                continue
            sub = k[len(prefix) :]
            if sub.startswith("layers."):
                layer_idx = int(sub.split(".")[1])
                if layer_idx >= keep_layers:
                    continue
            # Preserve FP32 on GDN decay parameters (A_log, dt_bias) per Qwen3.5 config!
            if sub.endswith((".A_log", ".dt_bias")):
                text_sd[sub] = v.float()
            else:
                text_sd[sub] = v.to(dtype=dtype)
        del raw_sd

    model.to(dtype=dtype)
    for name, p in model.named_parameters():
        if name.endswith((".A_log", ".dt_bias")):
            p.data = p.data.float()
    missing, unexpected = model.load_state_dict(text_sd, strict=False)
    real_missing = [k for k in missing if not k.endswith(".inv_freq")]
    if real_missing or unexpected:
        raise RuntimeError(
            f"{repo} text load mismatch: missing={real_missing}, unexpected={unexpected}"
        )
    return model.to(device=device)


def load_qwen08_text_backbone(
    keep_layers: int = 20,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = False,
) -> nn.Module:
    """Backwards-compatible alias for loading Qwen3.5-0.8B text backbone."""
    return load_qwen_text_backbone(
        backbone="qwen35_08b",
        keep_layers=keep_layers,
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
    )


class _ToyLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.self_attn = nn.ModuleDict(
            {
                "q_proj": nn.Linear(dim, dim, bias=False),
                "o_proj": nn.Linear(dim, dim, bias=False),
            }
        )
        self.mlp = nn.ModuleDict(
            {
                "gate_proj": nn.Linear(dim, dim, bias=False),
                "down_proj": nn.Linear(dim, dim, bias=False),
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.1 * self.self_attn["o_proj"](F.silu(self.self_attn["q_proj"](x)))
        x = x + 0.1 * self.mlp["down_proj"](F.silu(self.mlp["gate_proj"](x)))
        return x


class ToyBackbone(nn.Module):
    """Tiny fast CPU backbone with identical interface for unit testing without HF downloads."""

    def __init__(self, vocab_size: int = 248320, dim: int = 1024, num_layers: int = 2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([_ToyLayer(dim) for _ in range(num_layers)])
        self.norm = RMSNorm(dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return type("Out", (), {"last_hidden_state": x})()


class MossCombEncoder(nn.Module):
    """Unified MOSS text encoder supporting all 5 controlled ablation arms."""

    def __init__(self, cfg: EncoderConfig, backbone: nn.Module):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.backbone = backbone
        self.adapt_stats = apply_backbone_adaptation(self.backbone, cfg)

        # Resolve valid upper Full-Attention pyramid tap indices for v3/v4/v6 arms
        n_layers = len(getattr(self.backbone, "layers", []))
        if cfg.uses_pyramid:
            valid_taps = tuple(i for i in cfg.pyramid_taps if 0 <= i < n_layers - 1)
            if not valid_taps and n_layers >= 2:
                valid_taps = (0,)
            self.pyramid_tap_indices = valid_taps
            self.pyramid_tap: FullAttnPyramidTap | None = FullAttnPyramidTap(
                cfg.dim, num_taps=len(valid_taps) + 1
            )
        else:
            self.pyramid_tap_indices = ()
            self.pyramid_tap = None

        # v6 Innovation 1: Persistent Zero-Init Interleaved Anti-Causal Bridges after internal Full-Attn layers
        # Registered ONCE in __init__ (NOT removed before backward) so gradient_checkpointing recomputation
        # executes the exact same bridged forward graph while preserving 100% of `backbone.layers.*` key names!
        self._bridge_valid_mask: torch.Tensor | None = None
        self._bridge_handles: list[Any] = []
        if cfg.uses_interleaved_anticausal:
            valid_bridges = tuple(i for i in cfg.interleaved_layers if 0 <= i < n_layers - 1)
            if not valid_bridges and n_layers >= 2:
                valid_bridges = (0,)
            self.interleaved_layer_indices = valid_bridges
            self.interleaved_bridges: nn.ModuleDict | None = nn.ModuleDict(
                {
                    str(idx): ZeroInitAntiCausalBridge(
                        cfg.dim, cfg.heads, cfg.interleaved_bridge_dim, cfg.dropout
                    )
                    for idx in valid_bridges
                }
            )
            for idx in valid_bridges:
                key = str(idx)

                def _make_bridge_hook(layer_key: str):
                    def _hook(_mod, _inp, out):
                        bridge = self.interleaved_bridges[layer_key]
                        h_in = out[0] if isinstance(out, tuple) else out
                        vm = self._bridge_valid_mask
                        if vm is not None and vm.shape[:2] != h_in.shape[:2]:
                            vm = None
                        h_new = bridge(h_in, valid_mask=vm)
                        return (h_new, *out[1:]) if isinstance(out, tuple) else h_new

                    return _hook

                self._bridge_handles.append(
                    self.backbone.layers[idx].register_forward_hook(_make_bridge_hook(key))
                )
        else:
            self.interleaved_layer_indices = ()
            self.interleaved_bridges = None

        if cfg.arm in ("arm0_full24", "v2_keep24_base"):
            self.head_blocks = None
        elif cfg.arm == "arm1_bidir4":
            self.head_blocks = nn.ModuleList(
                [
                    BidirTransformerBlock(cfg.dim, cfg.heads, cfg.mlp_dim, cfg.dropout)
                    for _ in range(cfg.bidir_depth)
                ]
            )
        elif cfg.arm in (
            "v2_keep24_bidir2",
            "v3_pyramid_bidir2",
            "v4_pyramid_bidir4",
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
            "v8_neuro_interleaved_bidir4",
        ):
            self.head_blocks = nn.ModuleList(
                [
                    ZeroInitResidualBidirBlock(cfg.dim, cfg.heads, cfg.mlp_dim, cfg.dropout)
                    for _ in range(cfg.bidir_depth)
                ]
            )
        elif cfg.arm == "arm2_loop_bidir":
            self.head_blocks = LoopedBidirBlock(cfg)
        elif cfg.arm in ("arm3_loop_comb", "arm4_loop_comb_seft"):
            self.head_blocks = LoopedDualTrackCombBlock(cfg)
        elif cfg.arm == "v2_keep24_comb_v2":
            self.head_blocks = LoopedCombV2Block(cfg)
        elif cfg.arm == "v3_pyramid_comb":
            self.head_blocks = LoopedCombV3Block(cfg)
        else:
            raise ValueError(cfg.arm)

        # v7 MOSS-DiT Innovation #2: Learnable pre-suffix spatial-plan registers (RoPE Δ=8..7+R)
        if cfg.num_plan_tokens > 0:
            self.plan_tokens: nn.Parameter | None = nn.Parameter(
                torch.randn(cfg.num_plan_tokens, cfg.dim) * 0.02
            )
            self.plan_role_emb: nn.Parameter | None = nn.Parameter(
                torch.zeros(cfg.num_plan_tokens, cfg.dim)
            )
        else:
            self.plan_tokens = None
            self.plan_role_emb = None

        self.readout = ProjectionReadout(cfg.dim, cfg.readout_hidden, cfg.out_dim)

        # v7 MOSS-DiT Innovation #4b: Zero-init timestep-aware dual-phase conditioning adapter
        if cfg.use_time_adapter:
            self.time_adapter: TimestepConditionAdapter | None = TimestepConditionAdapter(
                cfg.dim, cfg.out_dim
            )
        else:
            self.time_adapter = None

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        head = sum(p.numel() for p in self.readout.parameters())
        if self.pyramid_tap is not None:
            head += sum(p.numel() for p in self.pyramid_tap.parameters())
        if self.interleaved_bridges is not None:
            head += sum(p.numel() for p in self.interleaved_bridges.parameters())
        if self.head_blocks is not None:
            head += sum(p.numel() for p in self.head_blocks.parameters())
        if self.plan_tokens is not None:
            head += self.plan_tokens.numel() + (self.plan_role_emb.numel() if self.plan_role_emb is not None else 0)
        if self.time_adapter is not None:
            head += sum(p.numel() for p in self.time_adapter.parameters())
        return {
            "total_params": total,
            "trainable_params": trainable,
            "head_params": head,
            "bridge_params": (
                sum(p.numel() for p in self.interleaved_bridges.parameters())
                if self.interleaved_bridges is not None
                else 0
            ),
            "time_adapter_params": (
                sum(p.numel() for p in self.time_adapter.parameters())
                if self.time_adapter is not None
                else 0
            ),
            **self.adapt_stats,
        }

    def _splice_pre_suffix(
        self,
        h: torch.Tensor,
        valid: torch.Tensor,
        role_ids: torch.Tensor,
        insert_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Insert `[B, R, D]` tokens RIGHT BEFORE each sample's 7 chat suffix tokens!

        Preserves the exact MOSS DiT RoPE phase `Δ = 1..7` for the 7 chat suffix tokens while
        placing the inserted tokens at `Δ = 8..7+R` right next to the image RoPE origin!
        """
        b, s, d = h.shape
        r = insert_tokens.shape[1]
        lens = [int(valid[i].sum().item()) for i in range(b)]
        s_new = s + r
        h_out = h.new_zeros((b, s_new, d))
        v_out = torch.zeros((b, s_new), device=h.device, dtype=torch.bool)
        r_out = torch.zeros((b, s_new), device=h.device, dtype=role_ids.dtype)
        for i, n in enumerate(lens):
            pre_len = max(n - 7, 0)
            suf_len = n - pre_len
            if pre_len > 0:
                h_out[i, :pre_len] = h[i, :pre_len]
                r_out[i, :pre_len] = role_ids[i, :pre_len]
            h_out[i, pre_len : pre_len + r] = insert_tokens[i].to(dtype=h.dtype)
            # role_id = 0 (body prior) for inserted plan/concept registers
            if suf_len > 0:
                h_out[i, pre_len + r : n + r] = h[i, pre_len:n]
                r_out[i, pre_len + r : n + r] = role_ids[i, pre_len:n]
            v_out[i, : n + r] = True
        return h_out, v_out, r_out, lens

    @staticmethod
    def _unsplice_pre_suffix(
        h_ext: torch.Tensor, orig_lens: list[int], r: int, orig_s: int
    ) -> torch.Tensor:
        """Inverse of `_splice_pre_suffix`: remove the `r` internal scratchpad registers cleanly."""
        b, _, d = h_ext.shape
        h_orig = h_ext.new_zeros((b, orig_s, d))
        for i, n in enumerate(orig_lens):
            pre_len = max(n - 7, 0)
            suf_len = n - pre_len
            if pre_len > 0:
                h_orig[i, :pre_len] = h_ext[i, :pre_len]
            if suf_len > 0:
                h_orig[i, pre_len:n] = h_ext[i, pre_len + r : n + r]
        return h_orig

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        role_ids: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_steps: bool = False,
        intervene_slots: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        concept_mid: torch.Tensor | None = None,
        concept_out: torch.Tensor | None = None,
        concept_tokens: torch.Tensor | None = None,
        emit_plan_tokens: bool = False,
        timestep: float | torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass on exact MOSS token grid (plus optional v7 `<PLAN>` / external concept tokens).

        Returns dict with:
          - 'pred': final [B, S_out, 4096] float32 conditioning tensor
          - 'pred_base': pre-timestep-adapter [B, S_out, 4096] tensor
          - 'delta_c': optional [B, S_out, 4096] timestep residual (v7 time_adapter only)
          - 'out_mask': [B, S_out] bool mask (matches `attention_mask` unless plan/concept tokens emitted)
          - 'out_lengths': [B] long lengths
          - 'step_preds': list of [B, S, 4096] per loop step (when return_all_steps=True)
          - 'salience': list of [B, S] salience gates per step (COMB arms only)
          - 'slots': final [B, K, D] COMB working-memory slots (COMB arms only)
          - 'diagnostics': per-step convergence & operator routing stats
        """
        valid = attention_mask.bool()
        # Expose valid mask for persistent v6/v7 interleaved anti-causal bridges (retained until next forward
        # so gradient_checkpointing recomputation sees the exact same mask!)
        self._bridge_valid_mask = valid
        # Run Qwen3.5 text backbone (with lightweight forward hooks if v3/v4/v6/v7 pyramid taps are active;
        # registered AFTER persistent bridge hooks so pyramid captures post-bridge representations!)
        captured: list[torch.Tensor] = []
        handles = []
        try:
            if self.pyramid_tap is not None:
                for idx in self.pyramid_tap_indices:
                    def _capture(_mod, _inp, out, _buf=captured):
                        _buf.append(out[0] if isinstance(out, tuple) else out)
                    handles.append(self.backbone.layers[idx].register_forward_hook(_capture))
            bb_out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask.long(),
                use_cache=False,
                return_dict=True,
            )
        finally:
            for hdl in handles:
                hdl.remove()

        h_0 = bb_out.last_hidden_state  # [B, S, D]
        if self.pyramid_tap is not None:
            h_0 = self.pyramid_tap([*captured, h_0])
        # Optional plug-and-play Concept Cartridge mid-space injection (zero-overhead when None)
        if concept_mid is not None:
            h_0 = h_0 + concept_mid.to(device=h_0.device, dtype=h_0.dtype)

        b, s, _ = h_0.shape
        head_dim = self.cfg.dim // self.cfg.heads
        out_valid = valid
        out_roles = role_ids
        orig_lens: list[int] | None = None

        step_preds: list[torch.Tensor] = []
        salience_list: list[torch.Tensor] = []
        diagnostics: list[dict[str, Any]] = []
        slots: torch.Tensor | None = None
        slot_div_loss = h_0.new_zeros((), dtype=torch.float32)
        fp_loss = h_0.new_zeros((), dtype=torch.float32)
        sink_band_loss = h_0.new_zeros((), dtype=torch.float32)

        if self.cfg.arm in ("arm0_full24", "v2_keep24_base"):
            h = h_0
            pred = self.readout(h, role_ids)
            if return_all_steps:
                step_preds.append(pred)
        elif self.cfg.arm in (
            "arm1_bidir4",
            "v2_keep24_bidir2",
            "v3_pyramid_bidir2",
            "v4_pyramid_bidir4",
            "v6_interleaved_bidir4",
            "v7_moss_dit_bidir4",
            "v8_neuro_interleaved_bidir4",
        ):
            if self.plan_tokens is not None:
                r_plan = self.plan_tokens.shape[0]
                p_exp = self.plan_tokens.unsqueeze(0).expand(b, -1, -1)
                h, v_ext, r_ext, orig_lens = self._splice_pre_suffix(h_0, valid, role_ids, p_exp)
                sin, cos = compute_1d_rope(h.shape[1], head_dim, h.device)
                for blk in self.head_blocks:
                    h = blk(h, sin, cos, v_ext)
                if emit_plan_tokens:
                    # Add dedicated per-plan-slot role bias right before readout while preserving suffix Δ=1..7!
                    if self.plan_role_emb is not None:
                        h_ro = h.clone()
                        for i, n in enumerate(orig_lens):
                            pre_len = max(n - 7, 0)
                            h_ro[i, pre_len : pre_len + r_plan] = (
                                h_ro[i, pre_len : pre_len + r_plan] + self.plan_role_emb.to(h.dtype)
                            )
                        h = h_ro
                    out_valid = v_ext
                    out_roles = r_ext
                else:
                    h = self._unsplice_pre_suffix(h, orig_lens, r_plan, s)
                    out_valid = valid
                    out_roles = role_ids
            else:
                sin, cos = compute_1d_rope(s, head_dim, h_0.device)
                h = h_0
                for blk in self.head_blocks:
                    h = blk(h, sin, cos, valid)
            pred = self.readout(h, out_roles)
            if return_all_steps:
                step_preds.append(pred)
        elif self.cfg.arm == "arm2_loop_bidir":
            sin, cos = compute_1d_rope(s, head_dim, h_0.device)
            t_steps = num_loops if num_loops is not None else self.cfg.default_loops
            h = h_0
            for step_idx in range(t_steps):
                h_prev = h
                h = self.head_blocks.forward_step(h, h_0, sin, cos, valid)
                with torch.no_grad():
                    rel_d = (
                        (h.float() - h_prev.float()).norm(dim=-1).mean()
                        / h_prev.float().norm(dim=-1).mean().clamp_min(1e-6)
                    )
                diagnostics.append({"step": step_idx + 1, "rel_delta": float(rel_d.item())})
                if return_all_steps or step_idx == t_steps - 1:
                    p_t = self.readout(h, role_ids)
                    step_preds.append(p_t)
            pred = step_preds[-1]
        elif self.cfg.arm == "v2_keep24_comb_v2":
            t_steps = num_loops if num_loops is not None else self.cfg.default_loops
            h = h_0
            slots = self.head_blocks.initial_slots(b, h.dtype)
            div_terms: list[torch.Tensor] = []
            last_fp = fp_loss
            for step_idx in range(t_steps):
                h, slots, s_div, fp_r, diag = self.head_blocks.forward_step(
                    step_idx, h, h_0, slots, valid, role_ids, intervene_slots=intervene_slots
                )
                div_terms.append(s_div)
                last_fp = fp_r
                diagnostics.append({"step": step_idx + 1, **diag})
                if return_all_steps or step_idx == t_steps - 1:
                    p_t = self.readout(h, role_ids)
                    step_preds.append(p_t)
            pred = step_preds[-1]
            slot_div_loss = sum(div_terms) / max(len(div_terms), 1)
            fp_loss = last_fp
        elif self.cfg.arm == "v3_pyramid_comb":
            t_steps = num_loops if num_loops is not None else self.cfg.default_loops
            h = h_0
            slots = self.head_blocks.initial_slots(b, h.dtype)
            div_terms = []
            band_terms: list[torch.Tensor] = []
            last_fp = fp_loss
            for step_idx in range(t_steps):
                h, slots, s_div, fp_r, s_band, diag = self.head_blocks.forward_step(
                    step_idx, h, h_0, slots, valid, role_ids, intervene_slots=intervene_slots
                )
                div_terms.append(s_div)
                band_terms.append(s_band)
                last_fp = fp_r
                diagnostics.append({"step": step_idx + 1, **diag})
                if return_all_steps or step_idx == t_steps - 1:
                    p_t = self.readout(h, role_ids)
                    step_preds.append(p_t)
            pred = step_preds[-1]
            slot_div_loss = sum(div_terms) / max(len(div_terms), 1)
            sink_band_loss = sum(band_terms) / max(len(band_terms), 1)
            # Dead-zone contraction hinge only for T >= 4 (exact zero gradient when rel_delta <= 0.15,
            # preventing naked L2 rate penalty from collapsing alpha -> 0!)
            if t_steps >= 4:
                fp_loss = F.relu(last_fp.clamp_min(1e-12).sqrt() - 0.15).square()
            else:
                fp_loss = h_0.new_zeros((), dtype=torch.float32)
        else:
            # v1 arm3_loop_comb / arm4_loop_comb_seft
            sin, cos = compute_1d_rope(s, head_dim, h_0.device)
            t_steps = num_loops if num_loops is not None else self.cfg.default_loops
            h = h_0
            slots = self.head_blocks.initial_slots(b, h.dtype)
            for step_idx in range(t_steps):
                h, slots, gamma, diag = self.head_blocks.forward_step(
                    step_idx, h, h_0, slots, sin, cos, valid, intervene_slots=intervene_slots
                )
                salience_list.append(gamma)
                diagnostics.append({"step": step_idx + 1, **diag})
                if return_all_steps or step_idx == t_steps - 1:
                    p_t = self.readout(h, role_ids)
                    step_preds.append(p_t)
            pred = step_preds[-1]

        # Optional plug-and-play Concept Cartridge 4096d readout injection (zero-overhead when None)
        if concept_out is not None:
            co = concept_out.to(device=pred.device, dtype=pred.dtype)
            pred = pred + co
            if step_preds:
                step_preds[-1] = pred

        # Optional v7 MOSS-DiT Innovation #4b: zero-init timestep-aware dual-phase conditioning
        pred_base = pred
        delta_c: torch.Tensor | None = None
        if self.time_adapter is not None:
            delta_c = self.time_adapter.compute_delta(h)
            if timestep is not None:
                pred = self.time_adapter.apply_timestep(pred_base, delta_c, timestep)
                if step_preds:
                    step_preds[-1] = pred

        # Optional plug-and-play external Concept Cartridge tokens `[B, R_c, 4096]` spliced right before suffix!
        if concept_tokens is not None:
            prev_valid = out_valid
            ct_in = concept_tokens.to(device=pred.device, dtype=pred.dtype)
            pred, out_valid, _, _ = self._splice_pre_suffix(pred, prev_valid, out_roles, ct_in)
            pred_base, _, _, _ = self._splice_pre_suffix(
                pred_base, prev_valid, out_roles, ct_in.to(dtype=pred_base.dtype)
            )
            if delta_c is not None:
                zero_ct = torch.zeros_like(concept_tokens, device=delta_c.device, dtype=delta_c.dtype)
                delta_c, _, _, _ = self._splice_pre_suffix(delta_c, prev_valid, out_roles, zero_ct)

        out_lengths = out_valid.long().sum(dim=1)
        return {
            "pred": pred,
            "pred_base": pred_base,
            "delta_c": delta_c,
            "out_mask": out_valid,
            "out_lengths": out_lengths,
            "step_preds": step_preds,
            "salience": salience_list,
            "slots": slots,
            "slot_div_loss": slot_div_loss,
            "fp_loss": fp_loss,
            "sink_band_loss": sink_band_loss,
            "diagnostics": diagnostics,
        }

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract compact delta checkpoint (head + pyramid + interleaved bridges + v7 plan/time + LoRA / unfrozen).
        Strips `._orig_mod.` if submodules were wrapped by `torch.compile`.
        Stores large 2D+ unfrozen backbone weights in BF16 (preserving FP32 on A_log/dt_bias/norms)
        so full-backbone checkpoints stay compact (~860 MB instead of 1.7 GB).
        """
        keep = {}
        trainable_names = {
            k.replace("._orig_mod.", ".") for k, p in self.named_parameters() if p.requires_grad
        }
        for k, v in self.state_dict().items():
            clean_k = k.replace("._orig_mod.", ".")
            if (
                clean_k in trainable_names
                or clean_k.startswith(
                    (
                        "head_blocks.",
                        "readout.",
                        "pyramid_tap.",
                        "interleaved_bridges.",
                        "time_adapter.",
                    )
                )
                or clean_k in ("plan_tokens", "plan_role_emb")
                or "lora_" in clean_k
                or clean_k.endswith((".evict_idx", ".reborn_gate", ".reborn_up", ".reborn_down"))
            ):
                t = v.detach().cpu()
                if clean_k.endswith(".evict_idx"):
                    t = t.to(torch.int32)
                elif (
                    clean_k.startswith("backbone.")
                    and "lora_" not in clean_k
                    and t.dtype == torch.float32
                    and t.ndim >= 2
                    and not clean_k.endswith((".A_log", ".dt_bias"))
                ):
                    t = t.to(torch.bfloat16)
                keep[clean_k] = t.contiguous()
        return keep

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        # Auto-wrap backbone MLPs into NeurogenesisMLP if checkpoint carries v8 reborn slices!
        if any(k.replace("._orig_mod.", ".").endswith(".evict_idx") for k in sd):
            from .neurogenesis_v8 import apply_neurogenesis_from_checkpoint_indices

            apply_neurogenesis_from_checkpoint_indices(
                self.backbone,
                {k.replace("._orig_mod.", "."): v for k, v in sd.items()},
            )

        # Handle loading clean checkpoints into either plain or torch.compile-wrapped submodules
        # at any nesting depth (e.g. `head_blocks.0._orig_mod.*` or `head_blocks.slot_ops._orig_mod.*`).
        cur_keys = set(self.state_dict().keys())
        clean_to_cur = {k.replace("._orig_mod.", "."): k for k in cur_keys}
        remapped: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            clean_k = k.replace("._orig_mod.", ".")
            target_k = clean_to_cur.get(clean_k, clean_k)
            if clean_k.endswith(".evict_idx"):
                v = v.to(torch.long)
            remapped[target_k] = v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in delta checkpoint: {unexpected[:10]}")
        bad_missing = [
            k
            for k in missing
            if k.replace("._orig_mod.", ".").startswith(
                (
                    "head_blocks.",
                    "readout.",
                    "pyramid_tap.",
                    "interleaved_bridges.",
                    "time_adapter.",
                )
            )
            or k.replace("._orig_mod.", ".") in ("plan_tokens", "plan_role_emb")
            or "lora_" in k
        ]
        if bad_missing:
            raise RuntimeError(f"Missing required keys in delta checkpoint: {bad_missing[:10]}")
