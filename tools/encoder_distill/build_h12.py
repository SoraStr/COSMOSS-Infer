"""Extend a pinned renderer without changing any of the signed older releases."""

import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_h6b import digest
from moss_h12_grid import roster

HERE = Path(__file__).parent
BASE = "5d5d4bcbfe70329d0f2f3e264495a6f0d3eddb50557d0f46aed2dd5d8c46f90e"


def runtime(s, grid):
    def change(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(old)
        s = s.replace(old, new)

    change("from moss_h8_grid import ARMS", "from moss_h12_grid import ARMS")
    change("a08d269abd21c82c9ff5e5557b1b804a057d9d854b95ec8db857f122884dcc7c", grid)
    change(
        "    checks(flat, study, root)",
        """    from importlib.metadata import version
    from moss_h8_grid import roster as h8
    from moss_ops4_grid import roster as ops4
    libraries = {n: version(n) for n in ("causal-conv1d","flash-linear-attention","fla-core","triton")}
    print("H12 runtime", libraries, flush=True)
    checks(flat, study, root)""",
    )
    change(
        "    seen.update(",
        """    seen.update(mc._fingerprint(v) for grid in (h8, ops4) for r in grid() for v in r["variants"].values())
    seen.update(""",
    )
    change("256 inputs", "64 inputs")
    change("vals[j + 4]", "vals[j + len(FORMS)]")
    change("range(4)", "range(len(FORMS))")
    change("if j < 4", "if j < len(FORMS)")
    change("FORMS[j % 4]", "FORMS[j % len(FORMS)]")
    change(
        '"grid": GRID,\n            "program"',
        '"grid": GRID,\n            "libraries": libraries,\n            "program"',
    )
    change('HERE.glob("moss_h8*.py")', 'HERE.glob("moss_*.py")')
    change("h8protocol.json", "h12protocol.json")
    change("1024", "len(grid)*len(ARMS)*len(SEEDS)")
    change(
        '    print("H8_RESULT"',
        '''    require(gd._digest(scores / dest.name) == gd._digest(dest), "Drive archive mismatch")
    print("H8_RESULT"''',
    )
    return s.replace("H8", "H12")


def build(folder):
    src = folder / f"H8-count-{BASE[:10]}.zip"
    if digest(src) != BASE:
        raise ValueError("base")
    with ZipFile(src) as z:
        files = {k: z.read(k) for k in z.namelist()}
    if files["__main__.py"].count(b'"h8"') != 2:
        raise ValueError("loader")
    files["__main__.py"] = files["__main__.py"].replace(b'"h8"', b'"h12"')
    grid = digest(roster())
    files["moss_h12.py"] = runtime(files["moss_h8.py"].decode(), grid).encode()
    for name in ("moss_ops4_grid.py", "moss_h12_grid.py"):
        files[name] = (HERE / name).read_bytes()
    proto = HERE / "H12_PROTOCOL.md"
    files["h12protocol.json"] = json.dumps(
        {"sha": digest(proto), "protocol": proto.read_text(), "grid": grid},
        ensure_ascii=False,
    ).encode()
    tmp = folder / "h12.tmp"
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError(k)
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    h = digest(tmp)
    dst = folder / f"H12-count-{h[:10]}.zip"
    tmp.replace(dst)
    print(dst, h, digest(proto), grid)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
