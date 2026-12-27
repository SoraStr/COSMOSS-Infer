"""Build the H2.3 runner from the frozen source and two trusted prior reports."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
MODULES = """corpus downstream fusion mix ops22_cell h1a h1_audit h1_cache h2 h2_cache h2_pairs h2_quads
           h2_response h2_train h22_gates h23 h23_backend h23_data h23_measure h23_lowp h23_scores""".split()


def reference(directory):
    data = {"weights": {}, "dev": {}, "tasks": {}, "real": {}}
    with ZipFile(directory / "H2-results.zip") as h:
        doc = json.loads(h.read("config.json"))
        config = doc["config"]
        expected = hashlib.sha256(
            json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:20]
        if expected != "b9faa4f9aba53625121a":
            raise ValueError("Different H2 source")
        for file, digest in config["code"].items():
            if hashlib.sha256((HERE / file).read_bytes()).hexdigest() != digest:
                raise ValueError("Original training module changed " + file)
        for arm in ["H2-0"] + config["arms"]:
            ref = json.loads(h.read("training/" + arm + "-dev.json"))
            if (
                ref["config"] != expected
                or ref["arm"] != arm
                or ref["best_epoch"] != (0 if arm == "H2-0" else 18)
            ):
                raise ValueError("Different training checkpoint")
            data["weights"][arm] = ref["weights"]
            data["dev"][arm] = ref["scores"]["all"]
            data["tasks"][arm] = {k: v for k, v in ref["scores"].items() if k.startswith("task:")}
    with ZipFile(directory / "H2.2-results.zip") as h:
        source = json.loads(h.read("manifest.json"))
        if source["training"] != expected:
            raise ValueError("Different H2.2 source")
        data["real_grids"] = [v for _, v in sorted(source["dev_grids"].items())]
        for row in csv.DictReader(io.StringIO(h.read("dev_summary.csv").decode("utf-8-sig"))):
            if row["subset"] == "all" and row["arm"] in ("H2-0", "H2-E", "json-frame", "local"):
                arm = {"json-frame": "E-json", "local": "E-local"}.get(row["arm"], row["arm"])
                key = {"raw": "token_rmse", "refined": "refined_rmse"}[row["stage"]]
                data["real"].setdefault(arm, {})[key] = float(row["token_rmse"])
    return data


def write_package(directory, output):
    packed = io.BytesIO()
    files = {f"moss_{mod}.py": (HERE / f"moss_{mod}.py").read_bytes() for mod in MODULES}
    files.update(
        {
            "__main__.py": (HERE / "h23_colab.py").read_bytes(),
            "historical.json": json.dumps(reference(directory), allow_nan=False, sort_keys=True).encode(),
            "README.md": (HERE / "H23.md").read_bytes(),
        }
    )
    with ZipFile(packed, "w") as z:
        for key, value in files.items():
            if key.endswith(".py"):
                compile(value, key, "exec")
            if b"/Users/" in value or b"hf_" + b"api_token=" in value or b"BEGIN PRIVATE KEY" in value:
                raise ValueError("Local information in " + key)
            z.writestr(ZipInfo(key), value, compress_type=ZIP_DEFLATED)
    digest = hashlib.sha256(packed.getvalue()).hexdigest()
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"H2.3-Blackwell-{digest[:10]}.zip"
    path.write_bytes(packed.getvalue())
    with ZipFile(path) as check:
        if check.testzip():
            raise ValueError("corrupt release")
    print(digest, path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write_package(a.reports, a.output)
