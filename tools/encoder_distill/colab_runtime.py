"""Restore MOSS Colab accelerators. Frozen H11 uses a separate reference process."""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("/content/drive/MyDrive/moss-distill")
H11 = "0621f481dc04663ad3f953b76e702d46584ca97a6f6661fb61ea5c400e1e3a22"
WHEEL_SHA = "b6fbcd6b75636e226378720aab47c52c328cf3af56800f6d6e2052a5dca9d411"
WHEEL_NAME = "causal_conv1d-1.7.0-cp313-cp313-linux_x86_64.whl"
MODE = {
    "reference": ("causal_conv1d", "fla"),
    "conv": ("fla",),
    "fla": ("causal_conv1d",),
    "both": (),
}
PACKAGES = ("causal-conv1d", "flash-linear-attention", "fla-core")
PYTHON = sys.executable


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wheel_for(root, env):
    if (
        env["python"],
        env["torch"],
        env["cuda"],
        env["sm"],
        env["machine"],
        env["os"],
    ) != ("cp313", "2.14.1+cu130", "13.0", "80", "x86_64", "Linux"):
        return None
    p = root / "runtime/wheels/cp313-torch2.14.1-cu130-sm80" / WHEEL_NAME
    if p.is_file() and digest(p) == WHEEL_SHA:
        return p
    return None


def environment():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required")
    return dict(
        python=f"cp{sys.version_info.major}{sys.version_info.minor}",
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sm="".join(map(str, torch.cuda.get_device_capability())),
        machine=platform.machine(),
        os=platform.system(),
        gpu=torch.cuda.get_device_name(),
    )


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def install(root, env):
    missing = {k for k in PACKAGES if not version(k)}
    if not missing:
        return
    with tempfile.TemporaryDirectory() as tmp:
        # Don't allow optional kernels to replace the ML framework in this runtime.
        constraints = Path(tmp) / "pinned.txt"
        constraints.write_text(
            "".join(
                f"{n}=={version(n)}\n"
                for n in (
                    "torch",
                    "torchvision",
                    "torchaudio",
                    "transformers",
                    "triton",
                )
                if version(n)
            )
        )
        cmd = [PYTHON, "-m", "pip", "install", "-c", str(constraints)]
        if missing.intersection({"flash-linear-attention", "fla-core"}):
            subprocess.run(
                [*cmd, "flash-linear-attention[cuda]==0.6.2", "fla-core==0.6.2"],
                check=True,
            )
        if "causal-conv1d" in missing and not version("causal-conv1d"):
            wheel = wheel_for(root, env)
            if wheel:
                subprocess.run([*cmd, "--no-deps", str(wheel)], check=True)
            else:
                subprocess.run(
                    [*cmd, "--no-build-isolation", "causal-conv1d==1.7.0"],
                    check=True,
                    env=dict(os.environ, MAX_JOBS=os.getenv("MAX_JOBS", "4")),
                )


def verify():
    import torch
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    with torch.inference_mode():
        torch.manual_seed(9411)
        x = torch.randn(1, 64, 64, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(64, 4, device=x.device, dtype=x.dtype)
        y = causal_conv1d_fn(x, w, activation="silu")
        q = torch.randn(1, 64, 2, 64, device=x.device, dtype=x.dtype)
        beta = torch.full(q.shape[:3], 0.5, device=x.device, dtype=x.dtype)
        z, _ = chunk_gated_delta_rule(
            q, q, q, g=-beta.float(), beta=beta, use_qk_l2norm_in_kernel=True
        )
        torch.cuda.synchronize()
        if (
            y.shape != x.shape
            or z.shape != q.shape
            or not all(torch.isfinite(v).all().item() for v in (y, z))
        ):
            raise RuntimeError("CUDA kernel smoke test failed")
    print("CUDA checks passed", {n: md.version(n) for n in PACKAGES}, flush=True)


def package(p):
    if not p.is_file() or digest(p) != H11:
        raise ValueError("Expected frozen H11 package " + H11)
    return p.resolve()


def replay_cmd(p):
    return [
        PYTHON,
        "-u",
        "-c",
        'import sys,runpy;sys.modules.update(causal_conv1d=None,fla=None);sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__")',
        str(package(p)),
        "--allow-liquid-code",
        "--trust-pipeline",
        "h11",
    ]


def worker(mode, p, folder):
    # Isolate the optional kernel selection before importing transformers.
    for name in MODE[mode]:
        sys.modules[name] = None
    sys.path.insert(0, str(package(p)))
    import torch
    from safetensors.torch import load_file, save_file

    import moss_ops22_cell as cell
    from moss_h4_render import tensor_sha
    from moss_h9_grid import grid

    with ZipFile(p) as z:
        locks = json.loads(z.read("h11protocol.json"))["locks"]
    rows = grid(False)
    if cell.signature(rows) != locks["dev"][:20]:
        raise ValueError("grid mismatch")
    tok = cell.load_tokenizer("teacher")
    model = cell.load_encoder("teacher")
    inputs = [
        (r["id"], cell.tokenize(tok, "teacher", cell.moss_text(r["prompt"]))[0])
        for r in rows
    ]

    def encode():
        torch.cuda.synchronize()
        t = time.perf_counter()
        results = {k: cell.encode_row(model, "teacher", ids) for k, ids in inputs}
        torch.cuda.synchronize()
        return results, time.perf_counter() - t

    first, cold = encode()
    warm = []
    for _ in range(3):
        values, elapsed = encode()
        warm.append(elapsed)
        if not all(torch.equal(first[k], values[k]) for k in first):
            raise RuntimeError("nonrepeatable output " + mode)
    refpath = folder / "reference.safetensors"
    if mode == "reference":
        save_file(first, str(refpath))
    ref = load_file(str(refpath))
    details = []
    for k, y in first.items():
        v = ref[k].float()
        diff = (y.float() - v).double()
        details.append(
            dict(
                id=k,
                sha=tensor_sha(y),
                match=tensor_sha(y) == locks["conditions"][k]["Qwen"],
                rel_l2=(diff.norm() / v.double().norm()).item(),
                max_abs=diff.abs().max().item(),
                changed=(diff != 0).sum().item(),
                values=y.numel(),
            )
        )
    hits = sum(r["match"] for r in details)
    result = dict(
        mode=mode,
        rows=details,
        matching=hits,
        first_pass=cold,
        warm=warm,
        median=sorted(warm)[1],
    )
    (folder / (mode + ".json")).write_text(json.dumps(result, allow_nan=False))
    print(
        "KERNEL",
        mode,
        "matched",
        hits,
        "/64",
        "warm",
        round(result["median"], 3),
        "max rel",
        max(r["rel_l2"] for r in details),
        flush=True,
    )
    if mode == "reference" and hits != len(rows):
        raise RuntimeError("Reference hashes failed")


def compare(p, root):
    package(p)
    env = environment()
    meta = dict(
        framework=env,
        packages={k: version(k) for k in (*PACKAGES, "transformers", "triton")},
        program=digest(Path(__file__)),
        source=H11,
        results={},
    )
    with tempfile.TemporaryDirectory() as tmp:
        for mode in MODE:
            print("KERNEL starting", mode, flush=True)
            subprocess.run(
                [
                    PYTHON,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--worker",
                    mode,
                    "--package",
                    str(p),
                    "--scratch",
                    tmp,
                ],
                check=True,
                env=dict(
                    os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
                ),
            )
            meta["results"][mode] = json.loads(
                (Path(tmp) / (mode + ".json")).read_text()
            )
    payload = json.dumps(meta, indent=2, allow_nan=False).encode()
    key = hashlib.sha256(payload).hexdigest()
    dest = Path("/content") / ("H11-kernels-" + key[:10] + ".json")
    dest.write_bytes(payload)
    if root.is_dir():
        target = root / "runtime" / dest.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        if digest(target) != key:
            raise RuntimeError("Drive mismatch")
    print("KERNEL_DONE", dest.name, key, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["setup", "compare", "replay"], nargs="?", default="setup"
    )
    p.add_argument(
        "--package",
        type=Path,
        default=Path("/content") / f"H11-execution-{H11[:10]}.zip",
    )
    p.add_argument("--worker", choices=MODE, help=argparse.SUPPRESS)
    p.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--verify", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker, args.package, args.scratch)
    if args.verify:
        return verify()
    env = environment()
    print("MOSS runtime", env, flush=True)
    if args.action == "replay":
        if not ROOT.is_dir():
            raise RuntimeError("Mount the project Drive first")
        return subprocess.run(replay_cmd(args.package), check=True)
    install(ROOT, env)
    subprocess.run(
        [PYTHON, "-u", str(Path(__file__).resolve()), "--verify"], check=True
    )
    if args.action == "compare":
        compare(args.package, ROOT)


if __name__ == "__main__":
    main()
