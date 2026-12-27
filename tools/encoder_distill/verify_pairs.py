"""Offline checks for an unpacked H11 or H12 evidence archive. No network or GPU."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from audit_h4_images import need

ROOT = Path(__file__).resolve().parent.parent


def check():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, rel = line.split("  ", 1)
        path = (ROOT / rel).resolve()
        need(path.is_relative_to(ROOT) and path.is_file(), "bad entry " + rel)
        with path.open("rb") as f:
            need(hashlib.file_digest(f, "sha256").hexdigest() == sha, rel)
    print("Evidence checksums OK", flush=True)


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def verify():
    check()
    out = ROOT / "replay"
    out.mkdir(exist_ok=True)
    if (ROOT / "raw/H11-execution.zip").exists():
        runner = "raw/H11-execution-0621f481dc.zip"
        run(
            "code/audit_h11.py",
            "raw",
            runner,
            "replay/base",
            "--labels",
            "labels/visual.txt",
        )
        run(
            "code/audit_kernels.py",
            "raw/H11-kernels-f55bbe9f7a.json",
            runner,
            "replay/base",
        )
        run(
            "code/audit_ops4.py",
            "raw/OPS4-count.zip",
            "raw/OPS4-count-ef64617987.zip",
            "replay/ops4",
            "--labels",
            "labels/ops4.txt",
        )
        h = 11
    else:
        run(
            "code/audit_h12.py",
            "raw/H12-count.zip",
            "raw/H12-count-0fe23b5080.zip",
            "replay/base",
            "--labels",
            "labels/visual.txt",
        )
        h = 12
    for path in sorted((ROOT / "verified").glob("*/*")):
        actual = out / path.relative_to(ROOT / "verified")
        if path.suffix == ".csv":
            need(actual.read_bytes() == path.read_bytes(), "CSV mismatch " + path.name)
        elif path.name == "audit.json":
            need(
                json.loads(actual.read_bytes()) == json.loads(path.read_bytes()),
                "JSON mismatch " + path.name,
            )
    if h == 12:
        from paired_gallery import mac_preview

        mac_preview(ROOT / "mac")
    print("H" + str(h), "verified", flush=True)


if __name__ == "__main__":
    verify()
