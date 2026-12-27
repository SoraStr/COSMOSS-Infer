"""Reproducible H9 runtime on the checksummed OPS4 release."""

import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_h6b import digest
from moss_h9_grid import grid

HERE = Path(__file__).parent
BASE = "ef64617987db18edaf3f6c74a3e4282d141c50f1fa166c33995f80c1d1991a97"


def build(folder):
    src = folder / f"OPS4-count-{BASE[:10]}.zip"
    if digest(src) != BASE:
        raise ValueError("base")
    with ZipFile(src) as z:
        files = {k: z.read(k) for k in z.namelist()}
    if files["__main__.py"].count(b'"ops4"') != 2:
        raise ValueError("main")
    files["__main__.py"] = files["__main__.py"].replace(b'"ops4"', b'"h9"')
    if files["moss_ops4_grid.py"] != (HERE / "moss_ops4_grid.py").read_bytes():
        raise ValueError("OPS4 template")
    for name in ["moss_h9.py", "moss_h9_grid.py", "moss_h9_model.py"]:
        files[name] = (HERE / name).read_bytes()
    p = HERE / "H9_PROTOCOL.md"
    fields = {
        "sha": digest(p),
        "protocol": p.read_text(),
        "train": digest(grid(True)),
        "dev": digest(grid(False)),
    }
    files["h9protocol.json"] = json.dumps(fields, ensure_ascii=False).encode()
    tmp = folder / "h9.tmp"
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError("path")
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    h = digest(tmp)
    dst = folder / f"H9-objects-{h[:10]}.zip"
    tmp.replace(dst)
    print(dst, h, digest(p))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
