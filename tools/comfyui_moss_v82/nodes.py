"""ComfyUI Custom Nodes for COSMOSS (<1 GiB GPU VRAM Text Encoder & Concept Cartridges)."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file as torch_save_safetensors

from .lite_encoder import MOSSLiteV82Encoder, load_cosmoss_cartridge

try:
    import folder_paths  # type: ignore[import-not-found]
except ImportError:
    folder_paths = None


def _discover_bundles() -> list[str]:
    found: list[str] = []
    search_roots: list[Path] = []
    if folder_paths is not None:
        for key in ("cosmoss", "text_encoders", "clip", "checkpoints"):
            try:
                search_roots.extend(Path(p) for p in folder_paths.get_folder_paths(key))
            except (KeyError, ValueError, RuntimeError):
                continue
    for root in search_roots:
        if not root.is_dir():
            continue
        for manifest in sorted(root.rglob("manifest.json")):
            if manifest.parent.is_dir():
                found.append(str(manifest.parent))
    return sorted(set(found))


def _resolve_path(raw_path: str, *, extra_bases: list[Path] | None = None) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute() or path.exists():
        return path
    candidates: list[Path] = []
    if folder_paths is not None:
        candidates.append(Path(folder_paths.base_path) / path)
    if extra_bases:
        for base in extra_bases:
            candidates.append(base / path)
            if path.suffix != ".safetensors":
                candidates.append(base / f"{raw_path}.safetensors")
    for cand in candidates:
        if cand.exists():
            return cand
    return path


class MOSSLiteV82Loader:
    """Loads a portable COSMOSS-TE 2B `<1 GiB` text encoder bundle (PyTorch CUDA/CPU/MPS or OpenVINO)."""

    CATEGORY = "COSMOSS"
    RETURN_TYPES = ("MOSS_LITE_V82",)
    RETURN_NAMES = ("moss_encoder",)
    FUNCTION = "load_encoder"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        bundles = _discover_bundles()
        default_path = bundles[0] if bundles else "models/text_encoders/cosmoss_te_pt_sub1g"
        return {
            "required": {
                "bundle_path": ("STRING", {"default": default_path, "multiline": False}),
                "device": (["auto", "cuda", "cpu", "mps", "openvino:CPU", "openvino:GPU"], {"default": "auto"}),
                "dtype": (["auto", "bf16", "fp16", "fp32"], {"default": "auto"}),
                "offload_after_encode": ("BOOLEAN", {"default": False}),
            }
        }

    def load_encoder(
        self, bundle_path: str, device: str = "auto", dtype: str = "auto", offload_after_encode: bool = False
    ) -> tuple[dict[str, Any]]:
        path = _resolve_path(bundle_path)
        encoder = MOSSLiteV82Encoder(path, device=device, dtype=dtype)
        handle = {
            "encoder": encoder,
            "target_device": encoder.device,
            "offload_after_encode": bool(offload_after_encode),
            "bundle_path": str(path.resolve()),
            "cartridges": [],
        }
        return (handle,)


class COSMOSSApplyCartridge:
    """Attaches a hot-pluggable COSMOSS Concept Cartridge (`.safetensors`) without mutating input."""

    CATEGORY = "COSMOSS"
    RETURN_TYPES = ("MOSS_LITE_V82",)
    RETURN_NAMES = ("moss_encoder",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "moss_encoder": ("MOSS_LITE_V82",),
                "cartridge_path": ("STRING", {"default": "models/cosmoss/cartridges/concept.safetensors", "multiline": False}),
                "scale": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "enabled": ("BOOLEAN", {"default": True}),
            }
        }

    def apply(
        self,
        moss_encoder: dict[str, Any],
        cartridge_path: str,
        scale: float = 1.0,
        enabled: bool = True,
    ) -> tuple[dict[str, Any]]:
        out = dict(moss_encoder)
        carts = list(moss_encoder.get("cartridges", []))
        eff_scale = float(scale)
        if not math.isfinite(eff_scale):
            raise ValueError(f"Cartridge scale must be finite, got {scale!r}")

        if enabled and cartridge_path.strip():
            extra_bases: list[Path] = []
            bp = moss_encoder.get("bundle_path")
            if bp:
                bdir = Path(bp)
                extra_bases.extend([bdir / "cartridges", bdir.parent / "cartridges", bdir.parent])
            resolved = _resolve_path(cartridge_path.strip(), extra_bases=extra_bases)

            enc = moss_encoder.get("encoder")
            mid_dim = 2048
            out_dim = 4096
            if enc is not None and hasattr(enc, "manifest"):
                mid_dim = int(enc.manifest.get("text_config", {}).get("hidden_size", 2048))
                out_dim = int(enc.manifest.get("encoder", {}).get("out_dim", 4096))

            loaded = load_cosmoss_cartridge(
                resolved,
                expected_mid_dim=mid_dim,
                expected_out_dim=out_dim,
            )
            carts.append(
                {
                    "path": loaded["path"],
                    "scale": eff_scale,
                    "enabled": True,
                    "loaded": loaded,
                }
            )
        out["cartridges"] = carts
        return (out,)


class MOSSLiteV82TextEncode:
    """Encodes a prompt with COSMOSS-TE 2B (<1 GiB GPU VRAM) into standard ComfyUI `CONDITIONING`."""

    CATEGORY = "COSMOSS"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "moss_encoder": ("MOSS_LITE_V82",),
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
            },
            "optional": {
                "max_length": ("INT", {"default": 4096, "min": 16, "max": 4096, "step": 16}),
            },
        }

    def encode(
        self, moss_encoder: dict[str, Any], text: str, max_length: int = 4096
    ) -> tuple[list[list[Any]]]:
        enc: MOSSLiteV82Encoder = moss_encoder["encoder"]
        target_device = moss_encoder["target_device"]
        offload = bool(moss_encoder.get("offload_after_encode", False))
        cartridges = moss_encoder.get("cartridges") or None

        if enc.model is not None and enc.device != target_device:
            enc.to(target_device)

        cond = (
            enc.encode(text, max_length=int(max_length), cartridges=cartridges)
            .to(device="cpu", dtype=torch.bfloat16)
            .contiguous()
        )

        if offload and enc.model is not None and target_device.type == "cuda":
            enc.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        # Standard ComfyUI CONDITIONING tuple list: [[tensor [1, S, 4096], meta_dict]]
        return ([[cond, {}]],)


class MOSSLiteV82ConditioningSave:
    """Saves ComfyUI positive/negative CONDITIONING to a `.safetensors` pair
    directly loadable by `moss-infer generate --conditioning <file.safetensors>`.
    """

    CATEGORY = "COSMOSS"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "output_path": ("STRING", {"default": "cosmoss_conditioning.safetensors"}),
            },
            "optional": {
                "negative": ("CONDITIONING",),
            },
        }

    def save(
        self, positive: list[list[Any]], output_path: str, negative: list[list[Any]] | None = None
    ) -> tuple[str]:
        pos_t = positive[0][0]
        if pos_t.ndim == 3:
            pos_t = pos_t[0]
        tensors = {"positive": pos_t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()}
        if negative is not None and len(negative) > 0:
            neg_t = negative[0][0]
            if neg_t.ndim == 3:
                neg_t = neg_t[0]
            tensors["negative"] = neg_t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        out_p = Path(output_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch_save_safetensors(tensors, str(out_p))
        return (str(out_p),)


# Clean COSMOSS aliases while keeping legacy class names intact for backward compatibility.
COSMOSSLoader = MOSSLiteV82Loader
COSMOSSTextEncode = MOSSLiteV82TextEncode
COSMOSSConditioningSave = MOSSLiteV82ConditioningSave

NODE_CLASS_MAPPINGS = {
    "MOSSLiteV82Loader": MOSSLiteV82Loader,
    "MOSSLiteV82TextEncode": MOSSLiteV82TextEncode,
    "MOSSLiteV82ConditioningSave": MOSSLiteV82ConditioningSave,
    "COSMOSSLoader": COSMOSSLoader,
    "COSMOSSTextEncode": COSMOSSTextEncode,
    "COSMOSSApplyCartridge": COSMOSSApplyCartridge,
    "COSMOSSConditioningSave": COSMOSSConditioningSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MOSSLiteV82Loader": "COSMOSS Loader (<1 GiB)",
    "MOSSLiteV82TextEncode": "COSMOSS Text Encode",
    "MOSSLiteV82ConditioningSave": "COSMOSS Save Conditioning",
    "COSMOSSLoader": "COSMOSS Loader (<1 GiB)",
    "COSMOSSTextEncode": "COSMOSS Text Encode",
    "COSMOSSApplyCartridge": "COSMOSS Apply Cartridge",
    "COSMOSSConditioningSave": "COSMOSS Save Conditioning",
}
