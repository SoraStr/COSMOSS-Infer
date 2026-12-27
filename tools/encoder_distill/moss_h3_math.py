"""H3 response energies and out-of-cell readout calibration for a single task/language/format."""

from __future__ import annotations

import numpy as np
import torch

from moss_h2_response import EDGES, differences
from moss_h3_design import CELLS, EDITS, N
from moss_h23_data import ALL, require

AXES = ("x", "y", "second")
SEED = 310042


def donor_weights(edits, scenes, device, seed=SEED):
    """For target (edit,scene), every donor omits the target scene across ALL edits."""
    e, s = np.indices((edits, scenes)).reshape(2, -1)
    keep = s[:, None] != s[None, :]
    same = e[:, None] == e[None, :]
    within = keep & same
    out = keep & ~same
    # Sign shuffle preserves the donor set. Flip orientation, never inspect the held-out residual.
    sign = np.random.default_rng(seed).choice([-1.0, 1.0], size=out.shape)
    return tuple(
        torch.as_tensor(a, dtype=torch.float64, device=device)
        for a in (
            within / (scenes - 1),
            out / ((edits - 1) * (scenes - 1)),
            out * sign / ((edits - 1) * (scenes - 1)),
        )
    )


def corrections(residual, edits=EDITS, scenes=N):
    """Inputs are ordered [A,B,C,D] x edit x scene. Correct with raw residual means, score with target scale."""
    shape = residual.shape
    cube = residual.reshape(4, edits * scenes, -1)
    within, cross, signed = donor_weights(edits, scenes, cube.device)
    same = within @ cube
    other = cross @ cube
    # A-only calibration, frozen across A/B/C/D; edits and scenes excluded separately.
    control = signed @ cube[0]
    return {
        "loo_same": same.reshape(shape),
        "loo_other": other.reshape(shape),
        "other_template": other[[2, 3, 0, 1]].reshape(shape),
        "A_to_target": other[0:1].expand_as(other).reshape(shape),
        "A_signed": control[None].expand_as(other).reshape(shape),
        "A_reverse": -other[0:1].expand_as(other).reshape(shape),
    }


def vector_stats(delta, scale, calibrate):
    """Use one weighted inner product for the zero response, model power, dot and residual."""
    teacher, student = delta[:, :1], delta[:, 1:]
    residual = student - teacher

    def per_region(v):
        return v.square().mean(-1) / scale[:, None, :]

    loss = per_region(residual)
    metrics = {
        "loss": loss.mean(-1),
        "zero": per_region(teacher).mean(-1).expand_as(loss[..., 0]),
        "student": per_region(student).mean(-1),
        "dot": ((student * teacher).mean(-1) / scale[:, None, :]).mean(-1),
        "loss_x": loss[..., 0],
        "loss_y": loss[..., 1],
        "loss_rest": loss[..., 2],
    }
    if calibrate:
        for key, estimate in corrections(residual).items():
            metrics[key] = per_region(residual - estimate).mean(-1)
    return metrics


def statistics(pool):
    """Pool [group,4,teacher+arms,region,channel]. No flattened corners or mixed sentences."""
    require(pool.ndim == 5 and pool.shape[1:4] == (4, len(ALL) + 1, 3), "Unexpected pool dimensions")
    require(len(pool) == len(CELLS) * EDITS * N, "Unbalanced calibration block")
    require(torch.isfinite(pool).all().item(), "Nonfinite Refiner pool")
    p = pool.double()
    levels = p[:, :, 0].square().mean(-1)
    scale = levels.mean(1).clamp_min(1e-6)
    edges = []
    for i, j in EDGES:
        edges.append(
            vector_stats(p[:, j] - p[:, i], ((levels[:, i] + levels[:, j]) / 2).clamp_min(1e-6), False)
        )
    result = {"first": {k: sum(d[k] for d in edges) / 4 for k in edges[0]}}
    for name, indices in {"x": (1, 0, 3, 2), "y": (2, 0, 3, 1), "second": (3, 1, 0, 2)}.items():
        a, b, c, d = indices
        change = (p[:, a] - p[:, b]) + (p[:, c] - p[:, d])
        if name != "second":
            change = change * 0.5
        result[name] = vector_stats(change, scale, True)
    # Compare against the frozen training function on E and F at every cell boundary.
    for i in range(0, len(pool), EDITS * N):
        for model in ("H2-E", "H2-F"):
            j = ALL.index(model)
            ref = differences(pool[i, :, j + 1], pool[i, :, 0])
            for key, z in zip(("first", "second"), ref, strict=True):
                require(
                    torch.isclose(z.double(), result[key]["loss"][i, j], rtol=3e-5, atol=2e-8).item(),
                    "H2 loss mismatch",
                )
    arrays = {}
    for name, d in result.items():
        flat = torch.stack(list(d.values()), dim=-1).cpu().numpy()
        require(np.isfinite(flat).all(), "Nonfinite response")
        v = dict(zip(d, flat.transpose(2, 0, 1), strict=True))
        require(
            np.allclose(v["loss"], v["zero"] + v["student"] - 2 * v["dot"], rtol=1e-9, atol=1e-12),
            "Energy mismatch",
        )
        arrays[name] = v
    return arrays
