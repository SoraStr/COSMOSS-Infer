"""Entry for python -u H2.3-Blackwell.zip, safe to rerun after disconnection."""

import argparse
import sys
import tempfile
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description="H2.3 · paired Refiner audit, no training")
    parser.add_argument("--profile", choices=["all", "core"], default="all")
    parser.add_argument("--root", default="/content/drive/MyDrive/moss-distill")
    parser.add_argument(
        "--no-accel", action="store_true", help="strict single-sentence Refiner, no graph capture"
    )
    parser.add_argument("--allow-liquid-code", action="store_true", required=True)
    parser.add_argument("--trust-pipeline", action="store_true", required=True)
    args = parser.parse_args()
    print("H2.3 · 启动只读复核，检查 CUDA、Drive 和原权重。", flush=True)
    with tempfile.TemporaryDirectory(prefix="h23-") as td:
        with ZipFile(sys.argv[0]) as z:
            for name in z.namelist():
                if name in ("__main__.py", "README.md"):
                    continue
                if Path(name).name != name or (
                    name != "historical.json" and not (name.startswith("moss_") and name.endswith(".py"))
                ):
                    raise ValueError("Unexpected file in bundle")
                with (Path(td) / name).open("xb") as f:
                    f.write(z.read(name))
        sys.path.insert(0, td)
        try:
            import moss_h23 as driver

            path = driver.run(root=args.root, profile=args.profile, auto=not args.no_accel)
            dest = Path("/content") / path.name
            copyfile(path, dest)
            print("报告已保存在 Drive", path, flush=True)
            print("H23_RESULT=" + str(dest), flush=True)
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    main()
