"""Standalone Zero-Dependency PyTorch & OpenVINO Runtime for COSMOSS-TE 2B (<1 GiB GPU VRAM).

Designed to drop directly into ComfyUI (`ComfyUI/custom_nodes/comfyui_moss_v82/`) OR be used by
`tools/seft_comb_deploy/moss_lite_gen.py`:
  - ZERO dependency on `transformers` (works in any ComfyUI venv regardless of transformers version!).
  - ZERO dependency on training code or HuggingFace downloads at runtime!
  - CPU-mmap `embed_table.safetensors` (`CpuMmapEmbedTable`) -> 0 GiB GPU VRAM for the 248,320-token vocab!
  - Supports `pt_sub1g` (Hadamard-256 W4 + INT8 + BF16 readout -> ~0.94 GiB GPU VRAM!), `pt_bf16`,
    and `openvino` (`encoder.xml/.bin` on Intel/AMD CPU & iGPU).
  - Supports hot-pluggable COSMOSS Concept Cartridges (`cosmoss-cartridge-v1` `.safetensors`:
    `concept_mid`, `concept_out`, and pre-suffix `concept_tokens` splicing).
  - Exact MOSS chat-template formatting and role-ID assignment matching the 9B teacher token grid 1-to-1.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as torch_load_safetensors
from tokenizers import Tokenizer
from torch import nn

MOSS_PREFIX_STR = "<|im_start|>user\n"
MOSS_SUFFIX_STR = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
MOSS_SUFFIX_LEN = 7
MAX_TOKENS = 4096

CARTRIDGE_FORMAT = "cosmoss-cartridge-v1"
CARTRIDGE_KEYS = ("concept_tokens", "concept_mid", "concept_out")
CARTRIDGE_MAX_TOKENS = 256


def splice_pre_suffix(h: torch.Tensor, insert_tokens: torch.Tensor, suffix_len: int = MOSS_SUFFIX_LEN) -> torch.Tensor:
    """Splice `[B, R, D]` (or `[R, D]` / `[1, R, D]`) right before the 7 MOSS chat suffix tokens.

    Matches `tools/seft_comb/comb_encoder.py::MossCombEncoder._splice_pre_suffix` bit-for-bit
    on unpadded sequences: `[prefix+body, insert_tokens..., 7_suffix]`.
    """
    b, s, d = h.shape
    ins = insert_tokens.to(device=h.device, dtype=h.dtype)
    if ins.ndim == 2:
        ins = ins.unsqueeze(0)
    if ins.ndim != 3 or ins.shape[2] != d:
        raise ValueError(f"Expected insert_tokens shape [R, {d}] or [B, R, {d}], got {tuple(insert_tokens.shape)}")
    if ins.shape[0] == 1 and b > 1:
        ins = ins.expand(b, -1, -1)
    elif ins.shape[0] != b:
        raise ValueError(f"insert_tokens batch {ins.shape[0]} does not match hidden batch {b}")
    pre_len = max(s - suffix_len, 0)
    return torch.cat((h[:, :pre_len, :], ins, h[:, pre_len:, :]), dim=1)


def load_cosmoss_cartridge(
    path: str | Path,
    *,
    expected_mid_dim: int = 2048,
    expected_out_dim: int = 4096,
    max_tokens: int = CARTRIDGE_MAX_TOKENS,
) -> dict[str, Any]:
    """Load and validate a standalone `cosmoss-cartridge-v1` `.safetensors` file (zero training deps)."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"COSMOSS cartridge not found: {p}")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        fmt = meta.get("format", "")
        if fmt != CARTRIDGE_FORMAT:
            raise ValueError(f"Invalid cartridge format in {p}: expected {CARTRIDGE_FORMAT!r}, got {fmt!r}")
        keys = sorted(f.keys())
        unknown = [k for k in keys if k not in CARTRIDGE_KEYS]
        if unknown:
            raise ValueError(f"Unknown tensor key(s) in cartridge {p}: {unknown}")
        if not keys:
            raise ValueError(f"Cartridge {p} contains no tensors (expected at least one of {CARTRIDGE_KEYS})")

        for k in keys:
            t = f.get_tensor(k)
            if t.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"Cartridge {p} tensor {k!r} must be BF16 or F32, got {t.dtype}")
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Cartridge {p} tensor {k!r} contains non-finite values")

            if k == "concept_tokens":
                if t.ndim == 3 and t.shape[0] == 1:
                    t = t[0]
                if t.ndim != 2 or t.shape[1] != expected_out_dim:
                    raise ValueError(
                        f"Cartridge {p} concept_tokens must be [R, {expected_out_dim}] or [1, R, {expected_out_dim}], "
                        f"got {tuple(t.shape)}"
                    )
                if not (1 <= t.shape[0] <= max_tokens):
                    raise ValueError(
                        f"Cartridge {p} concept_tokens R={t.shape[0]} out of range [1, {max_tokens}]"
                    )
            elif k == "concept_mid":
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                if t.ndim != 2 or t.shape[1] != expected_mid_dim or t.shape[0] < 1:
                    raise ValueError(
                        f"Cartridge {p} concept_mid must be [{expected_mid_dim}], [1, {expected_mid_dim}], "
                        f"or [S, {expected_mid_dim}], got {tuple(t.shape)}"
                    )
            elif k == "concept_out":
                if t.ndim == 1:
                    t = t.unsqueeze(0)
                if t.ndim != 2 or t.shape[1] != expected_out_dim or t.shape[0] < 1:
                    raise ValueError(
                        f"Cartridge {p} concept_out must be [{expected_out_dim}], [1, {expected_out_dim}], "
                        f"or [S, {expected_out_dim}], got {tuple(t.shape)}"
                    )
            tensors[k] = t.contiguous()

    raw_scale = meta.get("default_scale")
    default_scale = 1.0
    if raw_scale is not None and str(raw_scale).strip() != "":
        default_scale = float(raw_scale)
        if not math.isfinite(default_scale):
            raise ValueError(f"Cartridge {p} has non-finite default_scale={raw_scale!r}")

    return {
        "path": str(p),
        "metadata": meta,
        "default_scale": default_scale,
        "tensors": tensors,
    }


def _combine_cartridges(
    cartridges: list[Any] | None,
    *,
    seq_len: int,
    expected_mid_dim: int,
    expected_out_dim: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if not cartridges:
        return None, None, None

    mid_acc: torch.Tensor | None = None
    out_acc: torch.Tensor | None = None
    tok_parts: list[torch.Tensor] = []

    for item in cartridges:
        if isinstance(item, dict):
            if not item.get("enabled", True):
                continue
            loaded = item.get("loaded")
            if loaded is None:
                loaded = load_cosmoss_cartridge(
                    item["path"],
                    expected_mid_dim=expected_mid_dim,
                    expected_out_dim=expected_out_dim,
                )
            raw_scale = item.get("scale")
        elif isinstance(item, tuple) and len(item) == 2:
            cart_path, raw_scale = item
            loaded = load_cosmoss_cartridge(
                cart_path,
                expected_mid_dim=expected_mid_dim,
                expected_out_dim=expected_out_dim,
            )
        else:
            loaded = load_cosmoss_cartridge(
                item,
                expected_mid_dim=expected_mid_dim,
                expected_out_dim=expected_out_dim,
            )
            raw_scale = None

        scale = float(loaded["default_scale"] if raw_scale is None else raw_scale)
        if not math.isfinite(scale):
            raise ValueError(f"Non-finite cartridge scale: {raw_scale!r}")

        tensors = loaded["tensors"]
        if "concept_mid" in tensors:
            cm = tensors["concept_mid"].float()
            if cm.shape[1] != expected_mid_dim or cm.shape[0] not in (1, seq_len):
                raise ValueError(
                    f"Cartridge {loaded['path']} concept_mid shape {tuple(cm.shape)} incompatible "
                    f"with seq_len={seq_len}, dim={expected_mid_dim}"
                )
            cm_s = cm * scale
            if mid_acc is None:
                mid_acc = cm_s
            else:
                target_s = max(mid_acc.shape[0], cm_s.shape[0])
                mid_acc = mid_acc.expand(target_s, -1) + cm_s.expand(target_s, -1)

        if "concept_out" in tensors:
            co = tensors["concept_out"].float()
            if co.shape[1] != expected_out_dim or co.shape[0] not in (1, seq_len):
                raise ValueError(
                    f"Cartridge {loaded['path']} concept_out shape {tuple(co.shape)} incompatible "
                    f"with seq_len={seq_len}, dim={expected_out_dim}"
                )
            co_s = co * scale
            if out_acc is None:
                out_acc = co_s
            else:
                target_s = max(out_acc.shape[0], co_s.shape[0])
                out_acc = out_acc.expand(target_s, -1) + co_s.expand(target_s, -1)

        if "concept_tokens" in tensors:
            ct = tensors["concept_tokens"].float()
            if ct.shape[1] != expected_out_dim:
                raise ValueError(
                    f"Cartridge {loaded['path']} concept_tokens shape {tuple(ct.shape)} incompatible "
                    f"with out_dim={expected_out_dim}"
                )
            tok_parts.append(ct * scale)

    concept_tokens = torch.cat(tok_parts, dim=0).unsqueeze(0) if tok_parts else None
    concept_mid = mid_acc.unsqueeze(0) if mid_acc is not None else None
    concept_out = out_acc.unsqueeze(0) if out_acc is not None else None
    return concept_mid, concept_out, concept_tokens


def moss_format_prompt(prompt: str) -> str:
    text = prompt.strip()
    if text.startswith("<tool_response>") and text.endswith("</tool_response>"):
        raise ValueError("MOSS rejects a tool response as the only user prompt")
    return MOSS_PREFIX_STR + text + MOSS_SUFFIX_STR


def build_role_ids(length: int, device: torch.device) -> torch.Tensor:
    if length < 10:
        raise ValueError(f"MOSS prompt must have >= 10 tokens (3 prefix + 7 suffix), got {length}")
    roles = torch.zeros((1, length), dtype=torch.long, device=device)
    roles[0, 0] = 1
    roles[0, 1] = 2
    roles[0, 2] = 3
    roles[0, length - 7 : length] = torch.arange(4, 11, dtype=torch.long, device=device)
    return roles


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[-1]
    y = x.float().reshape(-1, b)
    h = 1
    while h < b:
        y = y.reshape(-1, b // (2 * h), 2, h)
        a = y[:, :, 0, :]
        c = y[:, :, 1, :]
        y = torch.stack((a + c, a - c), dim=2).reshape(-1, b)
        h *= 2
    return (y * (b**-0.5)).reshape_as(x).to(dtype=x.dtype)


def _hadamard_signs(mod_path: str, cols: int, seed: int) -> torch.Tensor:
    h = hashlib.blake2b(f"{seed}:{mod_path}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(h, "little"))
    return torch.from_numpy(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=cols))


class CpuMmapEmbedTable:
    """Host-resident memory-mapped embedding lookup (0 GiB GPU VRAM)."""

    def __init__(self, path: Path, bits: int = 8, group_size: int = 64):
        self.path = Path(path)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        keys = set(self._handle.keys())
        self._weight = self._handle.get_slice("weight")
        self._scales = self._handle.get_slice("scales") if "scales" in keys else None

    def lookup(self, token_ids: list[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = sorted(set(token_ids))
        # Read each unique row directly from mmap without loading the 500 MB-1 GB table into RAM/VRAM
        rows: dict[int, torch.Tensor] = {}
        for tid in idx:
            w_row = self._weight[tid]
            if self._scales is None or self.bits == 16:
                rows[tid] = w_row.to(dtype=dtype)
            else:
                sc = self._scales[tid].float()  # [D // g]
                if self.bits == 8:
                    q = w_row.float().reshape(-1, self.group_size)
                else:
                    u = w_row.to(torch.int16)
                    lo = (u & 0xF) - 8
                    hi = ((u >> 4) & 0xF) - 8
                    q = torch.stack((lo, hi), dim=-1).reshape(-1, self.group_size).float()
                rows[tid] = (q * sc[:, None]).reshape(-1).to(dtype=dtype)
        out = torch.stack([rows[t] for t in token_ids], dim=0).unsqueeze(0)  # [1, S, D]
        return out.to(device=device, dtype=dtype)


class PackedQuantLinear(nn.Module):
    """Compact W4 / W8 per-group linear with optional Hadamard-256 activation rotation (<1 GiB GPU VRAM)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int,
        group_size: int = 64,
        hadamard_block: int = 0,
        hadamard_signs: torch.Tensor | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.hadamard_block = int(hadamard_block)
        if bits == 8:
            self.register_buffer("qweight", torch.empty((out_features, in_features), dtype=torch.int8))
        elif bits == 4:
            self.register_buffer("qweight", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        else:
            raise ValueError(f"Unsupported bits={bits}")
        self.register_buffer("scales", torch.empty((out_features, in_features // group_size), dtype=torch.float16))
        if hadamard_signs is not None and hadamard_block > 0:
            self.register_buffer("h_signs", hadamard_signs.float())
        else:
            self.h_signs = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x
        if self.h_signs is not None and self.hadamard_block > 0:
            b = self.hadamard_block
            y = inp * self.h_signs.to(device=inp.device, dtype=inp.dtype)
            inp = _fwht_last_dim(y.reshape(*inp.shape[:-1], self.in_features // b, b)).reshape_as(inp)

        if self.bits == 8:
            w = (
                self.qweight.to(dtype=inp.dtype).reshape(self.out_features, -1, self.group_size)
                * self.scales.to(dtype=inp.dtype).unsqueeze(-1)
            ).reshape(self.out_features, self.in_features)
        else:
            qw = self.qweight
            lo = (qw & 0x0F).to(torch.int8) - 8
            hi = ((qw >> 4) & 0x0F).to(torch.int8) - 8
            q = torch.stack((lo, hi), dim=-1).reshape(self.out_features, -1, self.group_size).to(dtype=inp.dtype)
            w = (q * self.scales.to(dtype=inp.dtype).unsqueeze(-1)).reshape(self.out_features, self.in_features)
        return F.linear(inp, w)


class OffsetRMSNorm(nn.Module):
    """Qwen3.5 zero-centered RMSNorm: y = rms(x) * (1 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).to(x.dtype)


class StdRMSNorm(nn.Module):
    """Standard 1-centered RMSNorm matching `comb_encoder.RMSNorm`."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _compute_1d_rope(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = base ** (-torch.arange(half, device=device, dtype=torch.float32) / float(half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    freqs = torch.cat([freqs, freqs], dim=-1)
    return freqs.sin()[None, None, :, :], freqs.cos()[None, None, :, :]


def _apply_1d_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    rot = torch.cat([-b, a], dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


def _apply_qwen_partial_rope(x: torch.Tensor, rot_dim: int, theta: float) -> torch.Tensor:
    s = x.shape[2]
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / float(rot_dim)))
    freqs = torch.arange(s, device=x.device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    rot, rest = x[..., :rot_dim], x[..., rot_dim:]
    a, b = rot.chunk(2, dim=-1)
    rotated = torch.cat([-b, a], dim=-1)
    rot_out = (rot.float() * cos + rotated.float() * sin).to(x.dtype)
    return torch.cat([rot_out, rest], dim=-1)


def _make_linear(
    mod_path: str,
    in_f: int,
    out_f: int,
    *,
    bias: bool,
    qinfo: dict[str, Any],
) -> nn.Module:
    mod_bits = qinfo.get("module_bits", {})
    bits = int(mod_bits.get(mod_path, 16))
    if bits in (4, 8):
        g = int(qinfo.get("group_size", 64))
        had_set = set(qinfo.get("hadamard_modules", []))
        hb = int(qinfo.get("hadamard_block", 0)) if mod_path in had_set else 0
        hs = _hadamard_signs(mod_path, in_f, int(qinfo.get("hadamard_seed", 202606))) if hb > 0 else None
        return PackedQuantLinear(in_f, out_f, bits=bits, group_size=g, hadamard_block=hb, hadamard_signs=hs)
    return nn.Linear(in_f, out_f, bias=bias)


class Qwen35FullAttention(nn.Module):
    def __init__(self, prefix: str, tc: dict[str, Any], qinfo: dict[str, Any]):
        super().__init__()
        dim = int(tc["hidden_size"])
        self.num_heads = int(tc["num_attention_heads"])
        self.num_kv_heads = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        rope_p = tc.get("rope_parameters", {})
        self.rot_dim = int(self.head_dim * float(rope_p.get("partial_rotary_factor", 0.25)))
        self.rope_theta = float(rope_p.get("rope_theta", tc.get("rope_theta", 1e7)))
        eps = float(tc.get("rms_norm_eps", 1e-6))

        self.q_proj = _make_linear(f"{prefix}.q_proj", dim, 2 * self.num_heads * self.head_dim, bias=False, qinfo=qinfo)
        self.k_proj = _make_linear(f"{prefix}.k_proj", dim, self.num_kv_heads * self.head_dim, bias=False, qinfo=qinfo)
        self.v_proj = _make_linear(f"{prefix}.v_proj", dim, self.num_kv_heads * self.head_dim, bias=False, qinfo=qinfo)
        self.o_proj = _make_linear(f"{prefix}.o_proj", self.num_heads * self.head_dim, dim, bias=False, qinfo=qinfo)
        self.q_norm = OffsetRMSNorm(self.head_dim, eps)
        self.k_norm = OffsetRMSNorm(self.head_dim, eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q, gate = self.q_proj(x).view(b, s, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        gate = gate.reshape(b, s, self.num_heads * self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_qwen_partial_rope(q, self.rot_dim, self.rope_theta)
        k = _apply_qwen_partial_rope(k, self.rot_dim, self.rope_theta)
        rep = self.num_heads // self.num_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        out = (out.float() * torch.sigmoid(gate.float())).to(x.dtype)
        return self.o_proj(out)


class Qwen35GatedDeltaNet(nn.Module):
    def __init__(self, prefix: str, tc: dict[str, Any], qinfo: dict[str, Any]):
        super().__init__()
        dim = int(tc["hidden_size"])
        self.num_k_heads = int(tc["linear_num_key_heads"])
        self.num_v_heads = int(tc["linear_num_value_heads"])
        self.head_dim = int(tc["linear_value_head_dim"])
        self.key_dim = self.num_k_heads * self.head_dim
        self.value_dim = self.num_v_heads * self.head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel = int(tc["linear_conv_kernel_dim"])
        self.eps = float(tc.get("rms_norm_eps", 1e-6))

        self.in_proj_qkv = _make_linear(f"{prefix}.in_proj_qkv", dim, self.conv_dim, bias=False, qinfo=qinfo)
        self.in_proj_z = _make_linear(f"{prefix}.in_proj_z", dim, self.value_dim, bias=False, qinfo=qinfo)
        self.in_proj_b = _make_linear(f"{prefix}.in_proj_b", dim, self.num_v_heads, bias=False, qinfo=qinfo)
        self.in_proj_a = _make_linear(f"{prefix}.in_proj_a", dim, self.num_v_heads, bias=False, qinfo=qinfo)
        self.out_proj = _make_linear(f"{prefix}.out_proj", self.value_dim, dim, bias=False, qinfo=qinfo)

        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel, groups=self.conv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = StdRMSNorm(self.head_dim, self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).view(b, s, self.num_v_heads, self.head_dim)
        b_gate = self.in_proj_b(x)
        a_gate = self.in_proj_a(x)

        conv_in = qkv.transpose(1, 2)
        conv_out = F.conv1d(conv_in, self.conv1d.weight.to(conv_in.dtype), padding=self.conv_kernel - 1, groups=self.conv_dim)[
            ..., :s
        ]
        conv_out = F.silu(conv_out.float()).to(x.dtype).transpose(1, 2)

        q, k, v = torch.split(conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(b, s, self.num_k_heads, self.head_dim).float()
        k = k.view(b, s, self.num_k_heads, self.head_dim).float()
        v = v.view(b, s, self.num_v_heads, self.head_dim).float()
        if self.num_v_heads != self.num_k_heads:
            rep = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (self.head_dim**-0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b_gate.float())
        decay = torch.exp(-torch.exp(self.A_log.float()) * F.softplus(a_gate.float() + self.dt_bias.float()))

        state = torch.zeros((b, self.num_v_heads, self.head_dim, self.head_dim), device=x.device, dtype=torch.float32)
        outs = []
        for t in range(s):
            state = state * decay[:, t, :, None, None]
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
            delta = (vt - kv_mem) * beta[:, t, :, None]
            state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            outs.append((state * qt.unsqueeze(-1)).sum(dim=-2))
        core = torch.stack(outs, dim=1)  # [b, s, H, D]
        # Qwen3_5RMSNormGated
        h = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + self.eps)
        h = (h.to(x.dtype) * self.norm.weight.to(x.dtype)).float() * F.silu(z.float())
        return self.out_proj(h.to(x.dtype).reshape(b, s, self.value_dim))


class Qwen35MLP(nn.Module):
    def __init__(self, prefix: str, dim: int, inter: int, qinfo: dict[str, Any]):
        super().__init__()
        self.gate_proj = _make_linear(f"{prefix}.gate_proj", dim, inter, bias=False, qinfo=qinfo)
        self.up_proj = _make_linear(f"{prefix}.up_proj", dim, inter, bias=False, qinfo=qinfo)
        self.down_proj = _make_linear(f"{prefix}.down_proj", inter, dim, bias=False, qinfo=qinfo)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.silu(self.gate_proj(x).float()).to(x.dtype)
        return self.down_proj(g * self.up_proj(x))


class Qwen35DecoderLayer(nn.Module):
    def __init__(self, idx: int, tc: dict[str, Any], qinfo: dict[str, Any]):
        super().__init__()
        dim = int(tc["hidden_size"])
        inter = int(tc["intermediate_size"])
        eps = float(tc.get("rms_norm_eps", 1e-6))
        p = f"backbone.layers.{idx}"
        self.is_full = tc["layer_types"][idx] == "full_attention"
        self.input_layernorm = OffsetRMSNorm(dim, eps)
        if self.is_full:
            self.self_attn = Qwen35FullAttention(f"{p}.self_attn", tc, qinfo)
        else:
            self.linear_attn = Qwen35GatedDeltaNet(f"{p}.linear_attn", tc, qinfo)
        self.post_attention_layernorm = OffsetRMSNorm(dim, eps)
        self.mlp = Qwen35MLP(f"{p}.mlp", dim, inter, qinfo)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        x = x + (self.self_attn(h) if self.is_full else self.linear_attn(h))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class AntiCausalBridge(nn.Module):
    def __init__(self, prefix: str, dim: int, bridge_dim: int, heads: int, qinfo: dict[str, Any]):
        super().__init__()
        self.bridge_dim = bridge_dim
        self.heads = heads
        self.head_dim = bridge_dim // heads
        self.norm = StdRMSNorm(dim)
        self.qkv = _make_linear(f"{prefix}.qkv", dim, 3 * bridge_dim, bias=False, qinfo=qinfo)
        self.q_norm = StdRMSNorm(self.head_dim)
        self.k_norm = StdRMSNorm(self.head_dim)
        self.o_proj = _make_linear(f"{prefix}.o_proj", bridge_dim, dim, bias=False, qinfo=qinfo)

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, s, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = _apply_1d_rope(self.q_norm(q), sin, cos)
        k = _apply_1d_rope(self.k_norm(k), sin, cos)
        triu = torch.triu(torch.ones((s, s), device=x.device, dtype=torch.bool))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=triu[None, None, :, :], is_causal=False)
        out = out.transpose(1, 2).reshape(b, s, self.bridge_dim)
        return x + self.o_proj(out)


class PyramidTap(nn.Module):
    def __init__(self, dim: int, num_taps: int, qinfo: dict[str, Any]):
        super().__init__()
        self.tap_norms = nn.ModuleList([StdRMSNorm(dim) for _ in range(num_taps)])
        self.tap_logits = nn.Parameter(torch.zeros(num_taps))
        self.proj = _make_linear("pyramid_tap.proj", dim, dim, bias=False, qinfo=qinfo)
        self.pyramid_gate = nn.Parameter(torch.zeros(dim))

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        h_last = taps[-1]
        weights = torch.softmax(self.tap_logits.float(), dim=0).to(h_last.dtype)
        fused = sum(weights[i] * self.tap_norms[i](taps[i].to(h_last.dtype)) for i in range(len(taps)))
        return h_last + torch.tanh(self.pyramid_gate).to(h_last.dtype) * self.proj(fused)


class SwiGLU(nn.Module):
    def __init__(self, prefix: str, dim: int, hidden: int, qinfo: dict[str, Any]):
        super().__init__()
        self.gate_up = _make_linear(f"{prefix}.gate_up", dim, 2 * hidden, bias=False, qinfo=qinfo)
        self.down = _make_linear(f"{prefix}.down", hidden, dim, bias=False, qinfo=qinfo)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g.float()).to(x.dtype) * u)


class ZeroInitBidirBlock(nn.Module):
    def __init__(self, idx: int, dim: int, heads: int, mlp_dim: int, qinfo: dict[str, Any]):
        super().__init__()
        p = f"head_blocks.{idx}"
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = StdRMSNorm(dim)
        self.qkv = _make_linear(f"{p}.qkv", dim, 3 * dim, bias=False, qinfo=qinfo)
        self.q_norm = StdRMSNorm(self.head_dim)
        self.k_norm = StdRMSNorm(self.head_dim)
        self.o_proj = _make_linear(f"{p}.o_proj", dim, dim, bias=False, qinfo=qinfo)
        self.attn_gate = nn.Parameter(torch.zeros(dim))
        self.norm2 = StdRMSNorm(dim)
        self.ffn = SwiGLU(f"{p}.ffn", dim, mlp_dim, qinfo)
        self.ffn_gate = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, s, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = _apply_1d_rope(self.q_norm(q), sin, cos)
        k = _apply_1d_rope(self.k_norm(k), sin, cos)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(b, s, d)
        x = x + torch.tanh(self.attn_gate).to(x.dtype) * self.o_proj(out)
        x = x + torch.tanh(self.ffn_gate).to(x.dtype) * self.ffn(self.norm2(x))
        return x


class RoleReadout(nn.Module):
    def __init__(self, dim: int, hidden: int, out_dim: int, qinfo: dict[str, Any]):
        super().__init__()
        self.register_buffer("role_mean", torch.zeros(11, out_dim))
        self.register_buffer("role_scale", torch.ones(11, 1))
        self.role_emb = nn.Embedding(11, dim)
        self.norm = StdRMSNorm(dim)
        self.gate_up = _make_linear("readout.gate_up", dim, 2 * hidden, bias=False, qinfo=qinfo)
        self.out = _make_linear("readout.out", hidden, out_dim, bias=True, qinfo=qinfo)

    def forward(self, h: torch.Tensor, role_ids: torch.Tensor, *, return_fp32: bool = False) -> torch.Tensor:
        x = self.norm(h + self.role_emb(role_ids).to(h.dtype))
        g, u = self.gate_up(x).chunk(2, dim=-1)
        pred = self.out(F.silu(g.float()).to(h.dtype) * u).float()
        out = self.role_mean[role_ids].float() + pred * self.role_scale[role_ids].float()
        return out if return_fp32 else out.to(torch.bfloat16)


class StandaloneV82Model(nn.Module):
    """Complete standalone PyTorch COSMOSS-TE 2B text encoder (<1 GiB GPU VRAM)."""

    def __init__(self, manifest: dict[str, Any]):
        super().__init__()
        tc = manifest["text_config"]
        ec = manifest["encoder"]
        qinfo = manifest.get("quantization", {})
        self.dim = int(tc["hidden_size"])
        self.num_layers = int(tc["num_hidden_layers"])
        self.heads = int(ec.get("heads", 16))
        self.head_dim = self.dim // self.heads
        self.bridge_dim = int(ec.get("interleaved_bridge_dim", 0)) or (self.dim // 2)
        self.bridge_heads = max(1, self.heads // 2)
        self.interleaved_layers = tuple(int(i) for i in ec.get("interleaved_layers", [3, 7, 11, 15, 19]))
        self.pyramid_taps = tuple(int(i) for i in ec.get("pyramid_taps", [3, 7, 11, 15, 19]))

        self.backbone = nn.Module()
        self.backbone.layers = nn.ModuleList([Qwen35DecoderLayer(i, tc, qinfo) for i in range(self.num_layers)])
        self.backbone.norm = OffsetRMSNorm(self.dim, float(tc.get("rms_norm_eps", 1e-6)))

        self.interleaved_bridges = nn.ModuleDict(
            {
                str(idx): AntiCausalBridge(
                    f"interleaved_bridges.{idx}", self.dim, self.bridge_dim, self.bridge_heads, qinfo
                )
                for idx in self.interleaved_layers
            }
        )
        self.pyramid_tap = PyramidTap(self.dim, len(self.pyramid_taps) + 1, qinfo)
        self.head_blocks = nn.ModuleList(
            [
                ZeroInitBidirBlock(i, self.dim, self.heads, int(ec.get("mlp_dim", 5120)), qinfo)
                for i in range(int(ec.get("bidir_depth", 4)))
            ]
        )
        self.readout = RoleReadout(
            self.dim, int(ec.get("readout_hidden", 3072)), int(ec.get("out_dim", 4096)), qinfo
        )

    @classmethod
    def from_bundle(
        cls, bundle_dir: str | Path, *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16
    ) -> StandaloneV82Model:
        bdir = Path(bundle_dir)
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model = cls(manifest)
        sd = torch_load_safetensors(str(bdir / "model.safetensors"), device="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        real_missing = [k for k in missing if not k.endswith(".h_signs")]
        if real_missing or unexpected:
            raise RuntimeError(f"Bundle load mismatch: missing={real_missing[:8]}, unexpected={unexpected[:8]}")
        model.to(device=device)
        # Cast floating-point parameters to target dtype while preserving FP32 on sensitive buffers/norms/gates
        for name, p in model.named_parameters():
            if not name.endswith(
                (".A_log", ".dt_bias", ".tap_logits", ".attn_gate", ".ffn_gate", ".pyramid_gate")
            ) and not (not name.startswith("backbone.") and "norm" in name):
                p.data = p.data.to(dtype=dtype)
        model.eval()
        return model

    def forward_from_embeds(
        self,
        inputs_embeds: torch.Tensor,
        role_ids: torch.Tensor,
        *,
        concept_mid: torch.Tensor | None = None,
        concept_out: torch.Tensor | None = None,
        concept_tokens: torch.Tensor | None = None,
        return_fp32: bool = False,
    ) -> torch.Tensor:
        x = inputs_embeds
        s = x.shape[1]
        b_sin, b_cos = _compute_1d_rope(s, self.bridge_dim // self.bridge_heads, x.device)
        h_sin, h_cos = _compute_1d_rope(s, self.head_dim, x.device)
        tap_set = set(self.pyramid_taps)
        captured: list[torch.Tensor] = []

        for idx, layer in enumerate(self.backbone.layers):
            x = layer(x)
            key = str(idx)
            if key in self.interleaved_bridges:
                x = self.interleaved_bridges[key](x, b_sin, b_cos)
            if idx in tap_set:
                captured.append(x)

        x = self.backbone.norm(x)
        x = self.pyramid_tap([*captured, x])
        if concept_mid is not None:
            cm = concept_mid.to(device=x.device, dtype=x.dtype)
            if cm.ndim == 1:
                cm = cm[None, None, :]
            elif cm.ndim == 2:
                cm = cm.unsqueeze(0)
            if cm.shape[-1] != x.shape[-1] or cm.shape[1] not in (1, x.shape[1]):
                raise ValueError(
                    f"concept_mid shape {tuple(concept_mid.shape)} incompatible with hidden {tuple(x.shape)}"
                )
            x = x + cm

        for blk in self.head_blocks:
            x = blk(x, h_sin, h_cos)

        pred = self.readout(x, role_ids, return_fp32=(return_fp32 or concept_out is not None))
        if concept_out is not None:
            co = concept_out.to(device=pred.device, dtype=torch.float32)
            if co.ndim == 1:
                co = co[None, None, :]
            elif co.ndim == 2:
                co = co.unsqueeze(0)
            if co.shape[-1] != pred.shape[-1] or co.shape[1] not in (1, pred.shape[1]):
                raise ValueError(
                    f"concept_out shape {tuple(concept_out.shape)} incompatible with readout {tuple(pred.shape)}"
                )
            pred = pred + co
            if not return_fp32:
                pred = pred.to(torch.bfloat16)

        if concept_tokens is not None:
            pred = splice_pre_suffix(pred, concept_tokens, suffix_len=MOSS_SUFFIX_LEN)
        return pred


class MOSSLiteV82Encoder:
    """High-level encoder wrapping either PyTorch (`pt_sub1g` / `pt_bf16`) or OpenVINO (`openvino`) bundles."""

    def __init__(self, bundle_dir: str | Path, *, device: str = "auto", dtype: str = "auto"):
        self.bundle_dir = Path(bundle_dir).expanduser().resolve()
        self.manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        self.format = self.manifest.get("format", "")
        self.tokenizer = Tokenizer.from_file(str(self.bundle_dir / "tokenizer.json"))

        ce = self.manifest["cpu_embed"]
        self.embed_table = CpuMmapEmbedTable(
            self.bundle_dir / ce["file"], bits=int(ce["bits"]), group_size=int(ce["group_size"])
        )
        emp_p = self.bundle_dir / "empty_negative.safetensors"
        self.empty_negative: torch.Tensor | None = None
        if emp_p.is_file():
            esd = torch_load_safetensors(str(emp_p), device="cpu")
            first_key = next(iter(esd.keys()))
            t = esd[first_key].to(torch.bfloat16)
            self.empty_negative = t.unsqueeze(0) if t.ndim == 2 else t

        self._ov_compiled = None
        self.model: StandaloneV82Model | None = None
        self.device_str = device

        if self.format == "seft-comb-openvino-v1" or device.lower().startswith("openvino"):
            import openvino as ov

            ov_dev = device.split(":", 1)[1] if ":" in device else "CPU"
            core = ov.Core()
            ir_model = core.read_model(str(self.bundle_dir / self.manifest.get("ir_xml", "encoder.xml")))
            self._ov_compiled = core.compile_model(ir_model, ov_dev)
            self.device = torch.device("cpu")
            self.dtype = torch.float32
        else:
            if device == "auto":
                if torch.cuda.is_available():
                    self.device = torch.device("cuda")
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = torch.device("mps")
                else:
                    self.device = torch.device("cpu")
            else:
                self.device = torch.device(device)
            if dtype == "auto":
                self.dtype = torch.bfloat16 if self.device.type != "cpu" else torch.float32
            elif dtype == "bf16":
                self.dtype = torch.bfloat16
            elif dtype == "fp16":
                self.dtype = torch.float16
            else:
                self.dtype = torch.float32
            self.model = StandaloneV82Model.from_bundle(self.bundle_dir, device=self.device, dtype=self.dtype)

    def to(self, device: str | torch.device) -> None:
        if self.model is not None:
            self.device = torch.device(device)
            self.model.to(self.device)

    @torch.inference_mode()
    def encode(
        self,
        prompt: str,
        *,
        max_length: int = MAX_TOKENS,
        cartridges: list[Any] | None = None,
    ) -> torch.Tensor:
        """Return BF16 conditioning tensor of shape `[1, S_out, 4096]`."""
        has_active_cart = any(
            (not isinstance(item, dict)) or item.get("enabled", True) for item in (cartridges or [])
        )
        if prompt.strip() == "" and self.empty_negative is not None and not has_active_cart:
            return self.empty_negative.clone()

        formatted = moss_format_prompt(prompt)
        ids = self.tokenizer.encode(formatted, add_special_tokens=False).ids[:max_length]
        if len(ids) < 10:
            raise ValueError(f"Encoded prompt unexpectedly short ({len(ids)} tokens)")

        mid_dim = int(self.manifest["text_config"]["hidden_size"])
        out_dim = int(self.manifest["encoder"].get("out_dim", 4096))
        concept_mid, concept_out, concept_tokens = _combine_cartridges(
            cartridges,
            seq_len=len(ids),
            expected_mid_dim=mid_dim,
            expected_out_dim=out_dim,
        )
        if concept_tokens is not None and len(ids) + concept_tokens.shape[1] > MAX_TOKENS:
            raise ValueError(
                f"Prompt ({len(ids)}) + cartridge tokens ({concept_tokens.shape[1]}) exceeds MAX_TOKENS={MAX_TOKENS}"
            )

        if self._ov_compiled is not None:
            if concept_mid is not None:
                raise ValueError(
                    "OpenVINO backend does not support mid-layer concept_mid cartridges; "
                    "use PyTorch (CUDA/CPU/MPS) or native C++ moss-infer."
                )
            embeds = self.embed_table.lookup(ids, device=torch.device("cpu"), dtype=torch.float32).numpy()
            roles = build_role_ids(len(ids), device=torch.device("cpu")).numpy().astype(np.int64)
            out_np = self._ov_compiled([embeds, roles])[0]
            out = torch.from_numpy(np.array(out_np, copy=True)).float()
            if concept_out is not None:
                out = out + concept_out.float()
            out = out.to(torch.bfloat16)
            if concept_tokens is not None:
                out = splice_pre_suffix(out, concept_tokens, suffix_len=MOSS_SUFFIX_LEN)
            return out

        assert self.model is not None
        embeds = self.embed_table.lookup(ids, device=self.device, dtype=self.dtype)
        roles = build_role_ids(len(ids), device=self.device)
        out = self.model.forward_from_embeds(
            embeds,
            roles,
            concept_mid=concept_mid,
            concept_out=concept_out,
            concept_tokens=concept_tokens,
        )
        return out.to(dtype=torch.bfloat16)
