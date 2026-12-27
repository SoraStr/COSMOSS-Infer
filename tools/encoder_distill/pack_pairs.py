"""Create self-contained offline reports and evidence with no local usernames or paths."""

import argparse
import hashlib
import io
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
COMMON = [
    "audit_h4_images",
    "audit_h6b",
    "audit_h8",
    "audit_ops4",
    "audit_h11",
    "audit_h12",
    "audit_kernels",
    "build_h11",
    "build_h12",
    "h4_sheets",
    "moss_h4_judge",
    "moss_h4_prompts",
    "moss_h6_benchmark",
    "moss_h8_grid",
    "moss_h9_grid",
    "moss_ops4_grid",
    "moss_h12_grid",
    "moss_downstream",
    "colab_runtime",
    "test_colab_runtime",
    "test_h12",
    "h12_local",
    "h12_operations",
    "h6_mlx_dev",
    "verify_pairs",
    "paired_gallery",
]


def scan(name, buf):
    if name.endswith(".zip"):
        with ZipFile(io.BytesIO(buf)) as z:
            for n in z.namelist():
                if ".." in Path(n).parts or Path(n).is_absolute():
                    raise ValueError(n)
                if n.endswith((".zip", ".json", ".txt", ".csv", ".py", ".md")):
                    scan(n, z.read(n))
        return
    if any(
        q in buf
        for q in [
            str(Path.home()).encode(),
            Path.home().name.encode(),
            b"-----BEGIN PRIVATE KEY-----",
            b"Bearer ",
            b"HF_TOKEN=",
        ]
    ) or re.search(rb"hf_[a-zA-Z0-9]{28,}", buf):
        raise ValueError("private marker in " + name)


def pack(h, raw, work, runners, report, dest):
    files = {"code/" + n + ".py": HERE / (n + ".py") for n in COMMON}
    for n in (
        "paired_gallery.html",
        "COLAB_RUNTIME.md",
        "H11_PROTOCOL.md",
        "H12_PROTOCOL.md",
        "H9_PROTOCOL.md",
        "H10_PROTOCOL.md",
        "OPS4_PROTOCOL.md",
    ):
        files["code/" + n] = HERE / n
    files["gallery.html"] = report
    files["README.md"] = HERE / f"H{h}_RESULTS.md"
    if h == 11:
        zips = [
            "H9-pilot.zip",
            "H10-pilot.zip",
            "H11-execution.zip",
            "H11-kernels-f55bbe9f7a.json",
            "OPS4-count.zip",
        ]
        programs = [
            "H11-execution-0621f481dc.zip",
            "OPS4-count-ef64617987.zip",
            "H9-objects-94c8227e49.zip",
            "H10-comb-seft-89fb9cdafb.zip",
        ]
        folders = {"base": work / "h11", "ops4": work / "ops4" / "base"}
        files["labels/ops4.txt"] = folders["ops4"] / "visual.txt"
    else:
        zips = ["H12-count.zip"]
        programs = ["H12-count-0fe23b5080.zip", "H8-count-5d5d4bcbfe.zip"]
        folders = {"base": work / "h12" / "base"}
        for path in (work / "h12" / "mac").iterdir():
            if path.suffix in (".json", ".png"):
                files["mac/" + path.name] = path
    files["labels/visual.txt"] = folders["base"] / "visual.txt"
    for name in zips:
        files["raw/" + name] = raw / name
    for name in programs:
        files["raw/" + name] = runners / name
    for group, root in folders.items():
        for path in root.iterdir():
            if path.suffix in (".csv", ".jpg") or path.name == "audit.json":
                files["verified/" + group + "/" + path.name] = path
    sums = []
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    with ZipFile(tmp, "w") as z:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            scan(name, data)
            sums.append(hashlib.sha256(data).hexdigest() + "  " + name + "\n")
            z.writestr(
                ZipInfo(name),
                data,
                compress_type=ZIP_STORED
                if path.suffix in (".png", ".jpg", ".zip")
                else ZIP_DEFLATED,
            )
        z.writestr(ZipInfo("SHA256SUMS"), "".join(sums))
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("CRC")
    tmp.replace(dest)
    with dest.open("rb") as f:
        print(
            len(sums),
            dest.name,
            dest.stat().st_size,
            hashlib.file_digest(f, "sha256").hexdigest(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("h", type=int, choices=[11, 12])
    for k in ("raw", "work", "runners", "report", "dest"):
        p.add_argument(k, type=Path)
    pack(**vars(p.parse_args()))
