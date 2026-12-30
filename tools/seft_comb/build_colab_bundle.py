"""Package `tools/seft_comb` into a single standalone executable Colab zipapp.

Usage:
    python3 tools/seft_comb/build_colab_bundle.py
Outputs:
    tools/seft_comb/dist/seft_comb_colab-<sha10>.zip
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PKG_DIR = Path(__file__).resolve().parent
INCLUDE_FILES = (
    "__init__.py",
    "factorial_eval.py",
    "batched_render.py",
    "vlm_judge.py",
    "comb_encoder.py",
    "neurogenesis_v8.py",
    "dit_v8.py",
    "liquid_h6_eval.py",
    "seft_data.py",
    "train_comb.py",
    "quantize_seft.py",
    "colab_cli.py",
)

TOP_MAIN = """\"\"\"Standalone Colab executable zipapp for SEFT-COMB MOSS-Image experiments.\"\"\"
from seft_comb.colab_cli import main

if __name__ == "__main__":
    main()
"""


def build(out_dir: Path | None = None) -> tuple[Path, str]:
    dist = out_dir or (PKG_DIR / "dist")
    dist.mkdir(parents=True, exist_ok=True)
    tmp = dist / "seft_comb_colab.tmp"

    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        compile(TOP_MAIN, "__main__.py", "exec")
        z.writestr(ZipInfo("__main__.py"), TOP_MAIN.encode("utf-8"), compress_type=ZIP_DEFLATED)
        for name in INCLUDE_FILES:
            src = PKG_DIR / name
            data = src.read_bytes()
            compile(data, f"seft_comb/{name}", "exec")
            if b"/Users/" in data or b"BEGIN PRIVATE KEY" in data:
                raise ValueError(f"Sensitive local path/key leaked in {name}")
            z.writestr(
                ZipInfo(f"seft_comb/{name}"),
                data,
                compress_type=ZIP_DEFLATED,
            )

    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    dst = dist / f"seft_comb_colab-{digest[:10]}.zip"
    tmp.replace(dst)
    # Also write a stable pointer copy for convenient upload
    latest = dist / "seft_comb_colab.zip"
    latest.write_bytes(dst.read_bytes())
    return dst, digest


if __name__ == "__main__":
    path, sha = build()
    print(f"BUILT: {path}")
    print(f"SHA256: {sha}")
    print(f"SIZE: {path.stat().st_size / 1024:.1f} KiB")
