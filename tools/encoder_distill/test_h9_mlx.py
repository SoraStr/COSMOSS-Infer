"""Run once with Torch to write reference vectors, again with MLX to test all deployable heads."""

import sys
from pathlib import Path


def reference(folder, checkpoints):
    import torch
    from safetensors.torch import load_file, save_file

    from moss_h9_model import Controller

    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(185)
    for tag in ("H9-A", "H9-C", "H9-D"):
        net = Controller(tag)
        if checkpoints:
            net.load_state_dict(load_file(str(checkpoints / (tag + ".safetensors"))))
        else:
            torch.nn.init.normal_(net.up.weight, std=0.02)
        net.eval()
        h = torch.randn(1, 37, 512)
        base = torch.randn(1, 37, 4096)
        scale = torch.rand(1, 37, 1)
        with torch.no_grad():
            y, z = net(h, base, scale)
        save_file(
            dict(
                net.state_dict(), h=h[0], base=base[0], scale=scale[0], y=y[0], z=z[0]
            ),
            str(folder / (tag + ".safetensors")),
        )


def test(folder):
    import mlx.core as mx

    from h9_mlx import predict

    for tag in ("H9-A", "H9-C", "H9-D"):
        w = mx.load(str(folder / (tag + ".safetensors")))
        y, z = predict(w, tag, w["h"], w["base"], w["scale"])
        for key, p in (("y", y), ("z", z)):
            delta = p - w[key]
            err = float(
                mx.linalg.norm(delta)
                / mx.linalg.norm(w[key] - (w["base"] if key == "y" else 0))
            )
            print(tag, key, err)
            if not 0 <= err < 1e-4:
                raise ValueError("head mismatch")


if __name__ == "__main__":
    if sys.argv[1] == "torch":
        reference(Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif sys.argv[1] == "mlx":
        test(Path(sys.argv[2]))
    else:
        raise ValueError("backend")
