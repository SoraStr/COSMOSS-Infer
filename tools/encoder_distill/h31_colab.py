"""Launch from the existing Colab terminal. Runs in an isolated subprocess."""

import argparse
import fcntl
import sys
import tempfile
import threading
import time
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile


def heartbeat(stop, start):
    while not stop.wait(30):
        print(f"H3.1 · 进程运行中，累计 {time.monotonic() - start:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description="H3.1 frozen transfer experiment")
    p.add_argument("--root", default="/content/drive/MyDrive/moss-distill")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--no-accel", action="store_true")
    p.add_argument("--allow-liquid-code", action="store_true", required=True)
    p.add_argument("--trust-pipeline", action="store_true", required=True)
    args = p.parse_args()
    start = time.monotonic()
    print(
        "H3.1 · 只读已有权重。启动特征准备。"
        if args.prepare_only
        else "H3.1 · 只读已有权重。启动迁移评测。",
        flush=True,
    )
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop, start), daemon=True).start()
    with (
        tempfile.TemporaryDirectory(prefix="h31-run-") as td,
        Path("/tmp/moss-h3-transfer.lock").open("a") as lock,
    ):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("同一运行时已有 H3.1 作业，未重复启动。") from exc
        with ZipFile(sys.argv[0]) as z:
            for name in z.namelist():
                if name in ("__main__.py", "README.md"):
                    continue
                if Path(name).name != name or not (
                    name == "historical.json" or (name.startswith("moss_") and name.endswith(".py"))
                ):
                    raise ValueError("Unexpected bundle entry")
                with (Path(td) / name).open("xb") as f:
                    f.write(z.read(name))
        sys.path.insert(0, td)
        try:
            import moss_h31_data as data

            study, ds, ident = data.prepare(args.root)
            if args.prepare_only:
                data.extract(ds)
            else:
                import moss_h31 as driver

                result = driver.run(Path(args.root), study, ds, ident, auto=not args.no_accel)
                target = Path("/content") / result.name
                copyfile(result, target)
                if data.gd._digest(target) != data.gd._digest(result):
                    raise RuntimeError("Result copy mismatch")
                print("H31_RESULT=" + str(target), flush=True)
            print(f"H31_DONE {time.monotonic() - start:.1f}s", flush=True)
        finally:
            stop.set()
            sys.path.pop(0)


if __name__ == "__main__":
    main()
