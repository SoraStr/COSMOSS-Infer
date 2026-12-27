"""Execute in the existing runtime, leaving notebook state unchanged."""

import argparse
import fcntl
import sys
import tempfile
import threading
import time
from pathlib import Path
from zipfile import ZipFile


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, default=Path("/content/drive/MyDrive/moss-distill")
    )
    p.add_argument("--allow-liquid-code", action="store_true", required=True)
    p.add_argument("--trust-pipeline", action="store_true", required=True)
    p.add_argument("--batch", type=int, choices=(1, 16), default=16)
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "train",
            "render",
            "ops",
            "export",
            "score",
            "compress",
            "h5",
            "h51",
            "h52",
            "h6",
            "h6b",
            "h6m",
            "h7",
            "bench",
        ],
    )
    a, extra = p.parse_known_args()
    start = time.monotonic()
    stop = threading.Event()

    def pulse():
        while not stop.wait(30):
            print(f"H4 {a.stage} · {time.monotonic() - start:.0f}s", flush=True)

    print("H4", a.stage, "· boot", flush=True)
    threading.Thread(target=pulse, daemon=True).start()
    with (
        tempfile.TemporaryDirectory(prefix="h4-local-") as td,
        Path("/tmp/moss-h4.lock").open("a") as lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ZipFile(sys.argv[0]) as z:
            for k in z.namelist():
                if k == "__main__.py":
                    continue
                if Path(k).name != k or not (
                    k.endswith(".json")
                    or k == "H5-mlx-A.safetensors"
                    or (k.startswith("moss_") and k.endswith(".py"))
                ):
                    raise ValueError(k)
                (Path(td) / k).write_bytes(z.read(k))
        sys.path.insert(0, td)
        try:
            from moss_h4_data import prepare, restore

            if a.stage == "prepare":
                prepare(
                    restore(a.root),
                    a.root,
                    a.batch,
                    extra or ["natural", "joint", "lex"],
                )
            else:
                from importlib import import_module

                import_module(
                    (
                        "moss_"
                        if a.stage
                        in ("h5", "h51", "h52", "h6", "bench", "h6b", "h6m", "h7")
                        else "moss_h4_"
                    )
                    + a.stage
                ).main(a, extra)
            print("H4_DONE", a.stage, round(time.monotonic() - start, 1), flush=True)
        finally:
            stop.set()
            sys.path.pop(0)


if __name__ == "__main__":
    main()
