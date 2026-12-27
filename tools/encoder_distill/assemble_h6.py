"""Assemble the H6-key MLX runtime from existing assets and verified Colab outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

EXPECTED = "6dead6083959b3457304b3c5bec7dc23e0708789644e00eeac445343f33e9d8e"
PARITY = "c43f357d5f127868721c9612fb67e10be0d097143b30c65a5f8059a126688875"
BASE = "2ea9338745e8ea3c14e172df4d225aa581ef090aff4a67399f176bcf10095e09"
SOURCE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def assemble(h5, decoder, parity, target):
    if (
        sha(h5 / "assets/weights/release.json") != BASE
        or sha(decoder) != EXPECTED
        or sha(parity) != PARITY
    ):
        raise ValueError("unexpected input digest")
    if target.exists():
        raise FileExistsError(target)
    folder = target / "assets" / "weights"
    folder.mkdir(parents=True)
    with ZipFile(parity) as z:
        if set(z.namelist()) != {"parity.safetensors", "release.json"} or z.testzip():
            raise ValueError("invalid parity archive")
        for k in ("release.json", "parity.safetensors"):
            (folder / k).write_bytes(z.read(k))
    meta = json.loads((folder / "release.json").read_text())
    if (
        meta["identity"]["training"]["checkpoint"] != EXPECTED
        or meta["identity"]["arm"] != "H6-key"
    ):
        raise ValueError("H6 selection changed")
    for name in ("lex4.safetensors", "empty.safetensors"):
        shutil.copyfile(h5 / "assets" / "weights" / name, folder / name)
    shutil.copyfile(decoder, folder / "decoder.safetensors")
    for name, h in meta["files"].items():
        if sha(folder / name) != h:
            raise ValueError(name)
    for name in (
        "liquid.safetensors",
        "teacher-tokenizer.json",
        "liquid-tokenizer.json",
    ):
        shutil.copyfile(h5 / "assets" / name, target / "assets" / name)
    for name in ("Liquid-LICENSE.txt", "MOSS-LICENSE.txt"):
        shutil.copyfile(h5 / name, target / name)
    for name in ("liquid_mlx.py", "liquid_run.py", "launch_liquid.command"):
        shutil.copyfile(SOURCE / name, target / name)
    (target / "launch_liquid.command").chmod(0o755)
    print("H6 assembled with verified decoder and carrier", target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("h5", "decoder", "parity", "target"):
        p.add_argument(name, type=Path)
    assemble(**vars(p.parse_args()))
