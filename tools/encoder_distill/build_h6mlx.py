"""Bundle the recorded, versioned MLX prompt conditions with a separate replay entry point."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from build_a100 import BASE, HERE


def build(folder, payload):
    package = folder / ("H6-accept-" + BASE[:10] + ".zip")
    if hashlib.sha256(package.read_bytes()).hexdigest() != BASE:
        raise ValueError("package changed")
    with ZipFile(package) as z:
        files = {k: z.read(k) for k in z.namelist()}
    key = "H6-mlx-B.safetensors"
    if (
        hashlib.sha256(payload.read_bytes()).hexdigest()
        != "4925ba410e01c4b890adf50dfc3d9cfc4b28801a81e9dceeddfcab593724d98f"
    ):
        raise ValueError("expected exact run")
    files[key] = payload.read_bytes()
    files["moss_h6mlx.py"] = (HERE / "moss_h6mlx.py").read_bytes()
    s = (
        files["__main__.py"]
        .decode()
        .replace("H5-mlx-A.safetensors", key)
        .replace('"h6m"', '"h6mlx"')
    )
    if s.count('"h6mlx"') != 2:
        raise ValueError("unexpected loader")
    files["__main__.py"] = s.encode()
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError(k)
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    blob = buf.getvalue()
    h = hashlib.sha256(blob).hexdigest()
    path = folder / f"H6-mlxB-{h[:10]}.zip"
    path.write_bytes(blob)
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("CRC")
    print(h, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("payload", type=Path)
    build(**vars(p.parse_args()))
