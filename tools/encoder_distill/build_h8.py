"""Add the H8 module to the checksummed H7 runtime without changing previous results."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_h6b import digest
from moss_h8_grid import roster

BASE = "f1f6b60263adfe921a9e992c2c8bf6ef50b20b05e1268a5a19ee007442dd4c1b"
HERE = Path(__file__).parent


def build(folder):
    pkg = folder / f"H7-format-{BASE[:10]}.zip"
    if digest(pkg) != BASE:
        raise ValueError("wrong runtime")
    with ZipFile(pkg) as z:
        files = {k: z.read(k) for k in z.namelist()}
    if files["__main__.py"].count(b'"h7"') != 2:
        raise ValueError("loader")
    files["__main__.py"] = files["__main__.py"].replace(b'"h7"', b'"h8"')
    protocol = HERE / "H8_PROTOCOL.md"
    files["h8protocol.json"] = json.dumps(
        {"sha": digest(protocol), "protocol": protocol.read_text()}, ensure_ascii=False
    ).encode()
    for k in ("moss_h8.py", "moss_h8_grid.py"):
        files[k] = (HERE / k).read_bytes()
    if not all(
        digest(roster()).encode() in files[k] for k in ("h8protocol.json", "moss_h8.py")
    ):
        raise ValueError("grid drift")
    tmp = folder / "h8.tmp"
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError("private path")
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    h = digest(tmp)
    path = folder / ("H8-count-" + h[:10] + ".zip")
    tmp.replace(path)
    print(path, h, digest(protocol))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    build(**vars(p.parse_args()))
