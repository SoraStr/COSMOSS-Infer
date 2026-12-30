"""ComfyUI Custom Nodes for MOSS-Image Lite SEFT-COMB v8.2 (<1 GiB GPU VRAM Text Encoder)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file as torch_save_safetensors

from .lite_encoder import MOSSLiteV82Encoder

try:
    import folder_paths  # type: ignore[import-not-found]
except ImportError:
    folder_paths = None


def _discover_bundles() -> list[str]:
    found: list[str] = []
    search_roots: list[Path] = []
    if folder_paths is not None:
        for key in ("text_encoders", "clip", "checkpoints"):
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


class MOSSLiteV82Loader:
    """Loads a portable SEFT-COMB v8.2 `<1 GiB` text encoder bundle (PyTorch CUDA/CPU/MPS or OpenVINO)."""

    CATEGORY = "MOSS-Image Lite"
    RETURN_TYPES = ("MOSS_LITE_V82",)
    RETURN_NAMES = ("moss_encoder",)
    FUNCTION = "load_encoder"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        bundles = _discover_bundles()
        default_path = bundles[0] if bundles else "models/text_encoders/v82_pt_sub1g"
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
        path = Path(bundle_path).expanduser()
        if not path.is_absolute() and folder_paths is not None:
            cand = Path(folder_paths.base_path) / path
            if cand.is_dir():
                path = cand
        encoder = MOSSLiteV82Encoder(path, device=device, dtype=dtype)
        handle = {
            "encoder": encoder,
            "target_device": encoder.device,
            "offload_after_encode": bool(offload_after_encode),
            "bundle_path": str(path.resolve()),
        }
        return (handle,)


class MOSSLiteV82TextEncode:
    """Encodes a prompt with SEFT-COMB v8.2 (<1 GiB GPU VRAM) into standard ComfyUI MOSS `CONDITIONING`."""

    CATEGORY = "MOSS-Image Lite"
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

        if enc.model is not None and enc.device != target_device:
            enc.to(target_device)

        cond = enc.encode(text, max_length=int(max_length)).to(device="cpu", dtype=torch.bfloat16).contiguous()

        if offload and enc.model is not None and target_device.type == "cuda":
            enc.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        # Standard ComfyUI CONDITIONING tuple list: [[tensor [1, S, 4096], meta_dict]]
        return ([[cond, {}]],)


class MOSSLiteV82ConditioningSave:
    """Optional bridge node: saves ComfyUI positive/negative CONDITIONING to a `.safetensors` pair
    directly loadable by `moss-infer generate --conditioning <file.safetensors>`.
    """

    CATEGORY = "MOSS-Image Lite"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "output_path": ("STRING", {"default": "moss_v82_conditioning.safetensors"}),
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


NODE_CLASS_MAPPINGS = {
    "MOSSLiteV82Loader": MOSSLiteV82Loader,
    "MOSSLiteV82TextEncode": MOSSLiteV82TextEncode,
    "MOSSLiteV82ConditioningSave": MOSSLiteV82ConditioningSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MOSSLiteV82Loader": "MOSS-Image Lite v8.2 Encoder Loader (<1 GiB)",
    "MOSSLiteV82TextEncode": "MOSS-Image Lite v8.2 Text Encode",
    "MOSSLiteV82ConditioningSave": "MOSS-Image Lite Save Conditioning Pair",
}
