"""Deterministic Colab zipapp. Build using local H2 and H2.2 reference reports."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from build_h23 import HERE, MODULES, reference


def build(reports, output, prep=False):
    mods = [m for m in MODULES if m not in ("h23", "h23_lowp", "h23_measure", "h23_scores")]
    mods += ["h3_data", "h3_design"]
    if not prep:
        mods += ["h23_measure", "h23_scores", "h3", "h3_math", "h3_report"]
    files = {f"moss_{m}.py": (HERE / f"moss_{m}.py").read_bytes() for m in mods}
    files["__main__.py"] = (HERE / "h3_colab.py").read_bytes()
    files["historical.json"] = json.dumps(reference(reports), sort_keys=True, allow_nan=False).encode()
    if not prep:
        files["README.md"] = (HERE / "H3.md").read_bytes()
    b = io.BytesIO()
    with ZipFile(b, "w") as z:
        for key, value in files.items():
            if key.endswith(".py"):
                compile(value, key, "exec")
            if any(s in value for s in (b"/Users/", b"BEGIN PRIVATE KEY", b"hf_" + b"api_token=")):
                raise ValueError(key)
            z.writestr(ZipInfo(key), value, compress_type=ZIP_DEFLATED)
    data = b.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    prefix = "H3-prepare" if prep else "H3-Blackwell"
    path = output / f"{prefix}-{digest[:10]}.zip"
    path.write_bytes(data)
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("ZIP CRC failure")
    print(path, digest)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    build(args.reports, args.output, args.prepare_only)
