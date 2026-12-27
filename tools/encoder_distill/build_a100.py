"""Package a compatibility entrypoint without changing the locked B program or trained code."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
BASE = "fec17a5a3ec53cfd2a648bca30522fb12ff7f600726f9d919a69d0c84d49f1fd"


def patch_bank(raw):
    text = raw.decode()
    for src, dst in [
        ('        bank = ds.load("cuda")', "        from moss_h6m import block_bank"),
        (
            "                reader.counts.clear()",
            "                reader.counts.clear()\n                torch.cuda.reset_peak_memory_stats()\n                bank=block_bank(ds,groups)",
        ),
        (
            "                payload = op.blob(",
            "                del bank\n                payload = op.blob(",
        ),
        (
            "                        reader=dict(reader.counts),",
            "                        reader=dict(reader.counts),\n                        peak_gib=torch.cuda.max_memory_allocated()/2**30,\n                        paths=reader.stats[:],fallbacks=reader.rejections[:],",
        ),
        (
            '        version="ops32-v1",',
            '        version="ops32-v1",\n        runtime=ds.spec["identity"]["runtime"],placement="task-language",',
        ),
    ]:
        if text.count(src) != 1:
            raise RuntimeError(src)
        text = text.replace(src, dst)
    return text.encode()


def build(folder):
    archive = folder / ("H6-accept-" + BASE[:10] + ".zip")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != BASE:
        raise ValueError("original program integrity")
    with ZipFile(archive) as z:
        files = {n: z.read(n) for n in z.namelist()}
    files["moss_h6m.py"] = (HERE / "moss_h6m.py").read_bytes()
    files["moss_ops32.py"] = patch_bank(files["moss_ops32.py"])
    if b'"h6m"' not in files["__main__.py"]:
        raise ValueError("entrypoint")
    blob = io.BytesIO()
    with ZipFile(blob, "w") as z:
        for name, v in sorted(files.items()):
            if name.endswith(".py"):
                compile(v, name, "exec")
            if b"/Users/" in v or b"BEGIN PRIVATE KEY" in v:
                raise ValueError(name)
            z.writestr(ZipInfo(name), v, compress_type=ZIP_DEFLATED)
    h = hashlib.sha256(blob.getvalue()).hexdigest()
    out = folder / f"H6-A100-{h[:10]}.zip"
    out.write_bytes(blob.getvalue())
    print(h, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
