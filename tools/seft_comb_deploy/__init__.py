"""Apple Silicon MLX Deployment, SEFT-Jacobian INT4 Quantization, and Local Inference
for SEFT-COMB MOSS-Image Encoders (Qwen3.5-0.8B / 2B + Keep-24L + Head).
"""

from __future__ import annotations

__all__ = [
    "mlx_encoder",
    "quant_mlx",
    "export_mlx",
    "run_local",
]
