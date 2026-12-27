import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_h6b import digest

HERE = Path(__file__).parent
BASE = "94c8227e493095e17475ef22a19eeca2cdaf6c1ab2b867968765d7d84675245c"


def build(folder):
    src = folder / f"H9-objects-{BASE[:10]}.zip"
    if digest(src) != BASE:
        raise ValueError("base")
    with ZipFile(src) as z:
        files = {k: z.read(k) for k in z.namelist()}
    if files["__main__.py"].count(b'"h9"') != 2:
        raise ValueError("main")
    files["__main__.py"] = files["__main__.py"].replace(b'"h9"', b'"h10"')
    for n in ("moss_h10.py", "moss_h10_model.py"):
        files[n] = (HERE / n).read_bytes()
    proto = HERE / "H10_PROTOCOL.md"
    files["h10protocol.json"] = json.dumps(
        {"sha": digest(proto), "protocol": proto.read_text()}, ensure_ascii=False
    ).encode()
    tmp = folder / "h10.tmp"
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError("path")
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    h = digest(tmp)
    dst = folder / f"H10-comb-seft-{h[:10]}.zip"
    tmp.replace(dst)
    print(dst, h, digest(proto))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
