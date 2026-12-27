"""Content-addressed, deterministic GPU job package."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from build_h23 import HERE, MODULES, reference


def build(reports, output, mods, tag):
    keep = [
        m for m in MODULES if m not in ("h23", "h23_measure", "h23_scores", "h23_lowp")
    ]
    files = {
        f"moss_{m}.py": (HERE / f"moss_{m}.py").read_bytes()
        for m in keep + ["h4_data"] + mods
    }
    files["__main__.py"] = (HERE / "h4_colab.py").read_bytes()
    files["historical.json"] = json.dumps(
        reference(reports), allow_nan=False, sort_keys=True
    ).encode()
    if "h51" in mods:
        payload = (output / "H5-mlx-A.safetensors").read_bytes()
        if (
            hashlib.sha256(payload).hexdigest()
            != "b3ff20c1c68c48b65b16d4be563f7252a3ef9ae0c288e7d4ede4f4e08b9d9d49"
        ):
            raise ValueError("changed MLX input")
        files["H5-mlx-A.safetensors"] = payload
    b = io.BytesIO()
    with ZipFile(b, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if any(
                key in v
                for key in (b"/Users/", b"BEGIN PRIVATE KEY", b"hf_" + b"api_token=")
            ):
                raise ValueError(k)
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    buf = b.getvalue()
    h = hashlib.sha256(buf).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{tag}-{h[:10]}.zip"
    path.write_bytes(buf)
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("CRC")
    print(path, h)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("tag")
    p.add_argument("modules", nargs="*")
    args = p.parse_args()
    build(args.reports, args.output, args.modules, args.tag)
