"""Specialise the locked H8 renderer while preserving the base runtime and score code."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import json
import sys
from audit_h6b import digest
from moss_ops4_grid import roster

HERE = Path(__file__).parent
BASE = "5d5d4bcbfe70329d0f2f3e264495a6f0d3eddb50557d0f46aed2dd5d8c46f90e"
GRID = "28b240159faaa12cf232c48e5d338a81ad0d3054458306021e90fe28273914ce"


def runtime(s):
    def change(a, b):
        nonlocal s
        if s.count(a) != 1:
            raise ValueError(a)
        s = s.replace(a, b)

    change("from moss_h8_grid import ARMS", "from moss_ops4_grid import ARMS")
    change("a08d269abd21c82c9ff5e5557b1b804a057d9d854b95ec8db857f122884dcc7c", GRID)
    change(
        "    checks(flat, study, root)",
        """    from moss_h8_grid import roster as old8
    checks(flat, study, root)
    ctx=study.ctx
    sizes={r["id"]:len(ctx.tokenize(study.run_h1.exp.grid,"teacher",ctx.moss_text(r["prompt"]))[0]) for r in flat}
    for i in range(0,len(rows),4):
        for f in FORMS:
            require(len({sizes[r['id']+f] for r in rows[i:i+4]})==1,'quad token shift')
    require(all(sizes[r["id"]+"rows"]==sizes[r["id"]+"pad"] for r in rows),"length control")""",
    )
    change(
        "    seen.update(",
        """    seen.update(mc._fingerprint(p) for r in old8() for p in r['variants'].values())
    seen.update(""",
    )
    change("256 inputs", "192 inputs")
    change("moss_h8*.py", "moss_ops4*.py")
    change("h8protocol.json", "ops4protocol.json")
    change(
        "    return states, labels",
        """    from moss_ops4_probe import probe
    from moss_h4_render import tensor_sha
    from moss_h4_data import runtime
    identity=dict(labels=labels,seeds=SEEDS,runtime=runtime(),states={k:{f:tensor_sha(t) for f,t in v.items()} for k,v in states.items()})
    with gd._stage(torch):
        inputs.metrics=probe(study,states,root,identity)
    cell.atomic(Path('/content/OPS4-probe.json'),lambda tmp:tmp.write_bytes(inputs.metrics.read_bytes()))
    print("OPS4_PROBE",gd._digest(inputs.metrics),flush=True)
    return states, labels""",
    )
    change(
        "            z.write(extra_path",
        """            z.write(inputs.metrics,"probe.json")
            z.write(extra_path""",
    )
    change("1024", "len(grid)*len(ARMS)*len(SEEDS)")
    return s.replace("H8", "OPS4")


def build(folder):
    p = folder / f"H8-count-{BASE[:10]}.zip"
    if digest(p) != BASE or digest(roster()) != GRID:
        raise ValueError("unlocked")
    with ZipFile(p) as z:
        files = {k: z.read(k) for k in z.namelist()}
    if files["__main__.py"].count(b'"h8"') != 2:
        raise ValueError("main")
    files["__main__.py"] = files["__main__.py"].replace(b'"h8"', b'"ops4"')
    files["moss_ops4.py"] = runtime(files["moss_h8.py"].decode()).encode()
    for k in ("moss_ops4_probe.py", "moss_ops4_grid.py"):
        files[k] = (HERE / k).read_bytes()
    protocol = HERE / "OPS4_PROTOCOL.md"
    files["ops4protocol.json"] = json.dumps(
        dict(sha=digest(protocol), protocol=protocol.read_text()), ensure_ascii=False
    ).encode()
    tmp = folder / "ops4.tmp"
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError("private data")
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    h = digest(tmp)
    dst = folder / f"OPS4-count-{h[:10]}.zip"
    tmp.replace(dst)
    print(dst, h, digest(protocol))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
