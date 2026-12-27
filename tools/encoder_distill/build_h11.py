"""Build from the frozen H10 runtime and embed reference hashes, no model weights."""

import io
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_h4_images import sign
from audit_h6b import digest

HERE = Path(__file__).parent
BASE = "89fb9cdafbd203353c5b0968a8b640a450d27ed89e47f7dcc86ea1a6868a6599"
ARCHIVES = {
    "H9": "ee0a3ede80d10e5caaae556fa9b295f192b3e329ee29e7b2ed8ef34266e36c92",
    "H10": "5d76177e27c4ea4b78cafe1482e2b25483c6c4c58b91fa78f54afdd43003ecd3",
}


def locks(raw):
    facts = {}
    for name, hashval in ARCHIVES.items():
        path = raw / (name + "-pilot.zip")
        if digest(path) != hashval:
            raise ValueError(name)
        with ZipFile(path) as z:
            diag = json.loads(z.read("diag.json"))
            assert sign(diag["config"]) == diag["id"]
            with ZipFile(
                io.BytesIO(
                    z.read(next(k for k in z.namelist() if k.startswith("H4-dev-")))
                )
            ) as zi:
                m = json.loads(zi.read("manifest.json"))
                assert diag["conditions"] == m["conditions"]
                if name == "H9":
                    facts.update(
                        schedule=m["schedule"],
                        empty=m["empty"],
                        dev=digest(m["rows"]),
                        noise=json.loads(zi.read("images/d0_9511_Qwen.json"))["noise"],
                        bf16={k: v["H6-key"] for k, v in m["conditions"].items()},
                    )
                else:
                    facts.update(
                        conditions=m["conditions"],
                        run=diag["id"],
                        weights={k: v["sha"] for k, v in diag["train"].items()},
                    )
                    assert facts["schedule"] == m["schedule"] and facts[
                        "dev"
                    ] == digest(m["rows"])
                    for k, v in facts["weights"].items():
                        assert digest(z.read(k + ".safetensors")) == v
    return facts


def build(folder, raw):
    src = folder / f"H10-comb-seft-{BASE[:10]}.zip"
    if digest(src) != BASE:
        raise ValueError("base")
    with ZipFile(src) as z:
        files = {k: z.read(k) for k in z.namelist()}
    if files["__main__.py"].count(b'"h10"') != 2:
        raise ValueError("loader")
    files["__main__.py"] = files["__main__.py"].replace(b'"h10"', b'"h11"')
    files["moss_h11.py"] = (HERE / "moss_h11.py").read_bytes()
    proto = HERE / "H11_PROTOCOL.md"
    files["h11protocol.json"] = json.dumps(
        {"sha": digest(proto), "protocol": proto.read_text(), "locks": locks(raw)},
        ensure_ascii=False,
    ).encode()
    tmp = folder / "h11.tmp"
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files.items()):
            if k.endswith(".py"):
                compile(v, k, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError("path")
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    h = digest(tmp)
    dst = folder / f"H11-execution-{h[:10]}.zip"
    tmp.replace(dst)
    print(dst, h, digest(proto))


if __name__ == "__main__":
    build(
        Path(sys.argv[1]),
        Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "Downloads",
    )
