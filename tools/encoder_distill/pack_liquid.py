"""Create a deterministic, offline, private release. Include only the explicit file roster."""

import argparse
import hashlib
import shutil
import stat
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

FILES = [
    "liquid_mlx.py",
    "liquid_run.py",
    "launch_liquid.command",
    "README.md",
    "Liquid-LICENSE.txt",
    "MOSS-LICENSE.txt",
    "requirements.txt",
    "assets/liquid.safetensors",
    "assets/teacher-tokenizer.json",
    "assets/liquid-tokenizer.json",
    *[
        "assets/weights/" + k
        for k in (
            "lex4.safetensors",
            "decoder.safetensors",
            "empty.safetensors",
            "parity.safetensors",
            "release.json",
        )
    ],
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def package(folder):
    hashes = {name: sha(folder / name) for name in FILES}
    for name in FILES:
        p = folder / name
        if p.is_symlink():
            raise ValueError("Do not package links")
        if p.suffix in {".command", ".md", ".py", ".txt"} or name.endswith(
            "release.json"
        ):
            data = p.read_text()
            if any(
                s in data
                for s in ("/Users/", "PRIVATE KEY-----", "HF_TOKEN=", "Bearer ")
            ):
                raise ValueError("personal information in " + name)
    (folder / "SHA256SUMS").write_text(
        "".join(h + "  " + k + "\n" for k, h in hashes.items())
    )
    out = folder.with_suffix(".zip")
    tmp = out.with_suffix(".zip.part")
    with ZipFile(tmp, "w") as z:
        for name in FILES + ["SHA256SUMS"]:
            member = ZipInfo(folder.name + "/" + name)
            member.create_system = 3
            member.external_attr = (
                stat.S_IFREG | (0o755 if name.endswith(".command") else 0o644)
            ) << 16
            member.compress_type = (
                ZIP_STORED if name.endswith(".safetensors") else ZIP_DEFLATED
            )
            with (folder / name).open("rb") as inp, z.open(member, "w") as f:
                shutil.copyfileobj(inp, f, length=2**20)
    with ZipFile(tmp) as z:
        if z.testzip() or len(z.namelist()) != len(FILES) + 1:
            raise ValueError("bad ZIP")
        for name, digest in hashes.items():
            with z.open(folder.name + "/" + name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(name)
    tmp.replace(out)
    print(out, out.stat().st_size, sha(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    package(p.parse_args().folder)
