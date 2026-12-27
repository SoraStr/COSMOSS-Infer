"""Reproducibly append H7 to the exact previous A100 runtime."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_h6b import RUNNER, digest
from moss_h7_grid import roster

HERE = Path(__file__).parent


def build(folder):
    package = folder / f"H6-A100-{RUNNER[:10]}.zip"
    if digest(package) != RUNNER:
        raise ValueError("H6 runtime drift")
    with ZipFile(package) as z:
        files = {k: z.read(k) for k in z.namelist()}
    if files["__main__.py"].count(b'"h7"') != 2:
        raise ValueError("runtime entry")
    for name in ("moss_h7.py", "moss_h7_grid.py", "moss_h7_format.py"):
        files[name] = (HERE / name).read_bytes()
        compile(files[name], name, "exec")
    if digest(roster()).encode() not in files["moss_h7.py"]:
        raise ValueError("grid")
    protocol = (HERE / "H7_PROTOCOL.md").read_bytes()
    files["h7protocol.json"] = json.dumps(
        {"sha": hashlib.sha256(protocol).hexdigest(), "protocol": protocol.decode()},
        ensure_ascii=False,
    ).encode()
    tmp = folder / "h7.tmp"
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files.items()):
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError(k)
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    sha = digest(tmp)
    path = folder / f"H7-format-{sha[:10]}.zip"
    tmp.replace(path)
    print(path, sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    build(**vars(p.parse_args()))
