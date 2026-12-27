"""Offline H3.1 tests. No network calls, CUDA, or trained weights."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

import moss_h31 as runner
import moss_h31_design as design
import moss_h31_math as measure
import moss_h31_report as report
from moss_h23_backend import Reader
from moss_h23_data import sha
from test_h3 import CFG
from test_h23 import fixture


def mock_study():
    ds = NS(rows=[], groups={}, key="toy")
    current = design.generate(CFG)
    if sha(current) != runner.data.DESIGN:
        raise ValueError("Design mismatch")
    for key, rows in current.items():
        start = len(ds.rows)
        ds.rows.extend(dict(r, cohort=key) for r in rows)
        ds.groups[key] = [list(range(j, j + 4)) for j in range(start, len(ds.rows), 4)]
    return ds


class H31Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(31)

    def test_order_and_loss(self):
        toy = torch.randn(11, 4, 5, 3, 14)
        toy[:, :, 1] = toy[:, :, 0]
        toy[:, :, 2] = 0
        toy[:, :, 3] = -toy[:, :, 0]
        results = measure.scores(toy)
        for vals in results.values():
            np.testing.assert_allclose(vals["loss"][:, 0], 0)
            np.testing.assert_allclose(vals["loss"][:, 1], vals["zero"][:, 1])
            np.testing.assert_allclose(vals["loss"][:, 2], 4 * vals["zero"][:, 2])
        a, b, d = measure.components(toy)
        x, y, m = measure.components(toy[:, [1, 0, 3, 2]])
        torch.testing.assert_close(x, -a)
        torch.testing.assert_close(y, b)
        torch.testing.assert_close(m, -d)
        flat = toy.clone()
        flat[:, 3] = flat[:, 1] + flat[:, 2] - flat[:, 0]
        self.assertLess(float(measure.components(flat)[2].abs().max()), 1.0e-6)

    def test_fold_exclusions(self):
        idx = np.indices((2, 12, 6, 12)).reshape(4, -1)
        seen = []
        for k, (_, test, tr) in enumerate(measure.folds()):
            self.assertTrue((report.fold_ids()[test] == k).all())
            self.assertEqual(len(test), 108)
            seen.extend(test.tolist())
            for name, ids in tr.items():
                self.assertEqual(len(ids), len(test))
                self.assertFalse(set(test) & set(ids))
                for axis in range(4):
                    overlap = set(idx[axis, ids]) & set(idx[axis, test])
                    expected = (
                        axis
                        in {
                            "same_x": {1},
                            "same_y": {2},
                            "same_xy": {1, 2},
                            "in_template": {0},
                            "strict": set(),
                        }[name]
                    )
                    self.assertEqual(bool(overlap), expected)
            self.assertFalse(set(idx[2, tr["strict"]] % 2) & set(idx[2, test] % 2))
        self.assertEqual(sorted(seen), list(range(1728)))

    def test_no_target_teacher_leak(self):
        pool = torch.randn(48, 4, 5, 3, 6)
        output, ids = measure.probes(pool, 2, 2, 6)
        mask = ids == 15
        pool[mask, :, 0] *= 3
        other, _ = measure.probes(pool, 2, 2, 6)
        for key, d in output.items():
            np.testing.assert_allclose(d["student"][mask], other[key]["student"][mask] * 9, rtol=2e-6)
            np.testing.assert_allclose(d["dot"][mask], other[key]["dot"][mask] * 3, rtol=2e-6, atol=1e-6)

    def test_kernel_sign_and_known_target(self):
        a = torch.eye(7, dtype=torch.float64)
        b = a.roll(1, 0)
        d = a.roll(2, 0)

        def fit(x, m):
            return measure.project(a, b, d, d, x, b, m, seed=12)

        baseline, opposite = fit(a, d), fit(-a, -d)
        for name in ("linear", "product", "direction"):
            torch.testing.assert_close(baseline[name], d * 0.5)
            torch.testing.assert_close(opposite[name], -baseline[name])
        torch.testing.assert_close(baseline["fit_scale"], d)
        self.assertTrue(torch.isfinite(fit(a * 0, d * 0)["direction"]).all())

    def test_real_heads_readout(self):
        ds, bank, models, _ = fixture()

        class Text(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4096, 12)

            def forward(self, x, rope):
                return self.proj(x) + rope

        def rope(h, w, n, dev):
            return torch.ones(1, h * w + n, 1, device=dev)

        reader = Reader(Text().eval().bfloat16(), rope, auto=False)
        with torch.no_grad():
            pool, g = runner.read_pool(reader, ds, bank, models, [[2, 3, 4, 5]])
        self.assertEqual(pool.shape, (1, 4, 5, 3, 12))
        self.assertEqual(g[..., 4].sum(), 0)
        torch.testing.assert_close(pool[:, :, 1], pool[:, :, 4])
        self.assertEqual(sum(reader.counts.values()), 20)

    def test_full_export(self):
        ds = mock_study()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def create_fake_block(*args):
                pool = torch.randn(report.N, 4, 5, 3, 8)
                gate = np.tile(np.array([12, 8, 2, 2, 1, 0, 1, 0], dtype=np.int32), (report.N, 4, 1))
                return pool, gate

            with patch.object(runner, "read_pool", side_effect=create_fake_block):
                arr = runner.evaluate(None, None, None, None, None)
            # Run the production save, resume and export code on a complete Cartesian fixture.
            with (
                patch.object(runner.data, "extract", side_effect=RuntimeError("stop before GPU")),
                self.assertRaisesRegex(RuntimeError, "stop before GPU"),
            ):
                runner.run(root, None, ds, {})
            folder = next((root / runner.data.VERSION).iterdir())
            for key, gs in runner.blocks(ds):
                path = folder / "parts" / (key + ".npz")
                runner.save(
                    path,
                    key,
                    folder.name,
                    gs,
                    arr,
                    {"counts": {"single": 34560}, "seconds": 1.0, "peak_gib": 0.1},
                )
                with self.assertRaises(ValueError):
                    runner.load(path, key, folder.name, gs[::-1])
            with patch.object(runner.data, "extract", side_effect=AssertionError("recomputed")):
                result = runner.run(root, None, ds, {})
            doc, tables = report.replay(result)
            self.assertEqual(len(tables["summary"]), 2592)
            self.assertEqual(doc["primary"]["n"], 384)
            v = arr["native"].reshape(2, 12, 6, 12, 4, 4, 7)[1, 8:, 4:, :, 3, 1, :].reshape(-1, 7)
            self.assertAlmostEqual(
                doc["primary"]["gain_pct"], 100 * (1 - v[:, 3].sum() / v[:, 0].sum()), places=11
            )
            arr["native"][1, 0, 1, 3] += 1
            with self.assertRaises(ValueError):
                report.validate_block(arr)


if __name__ == "__main__":
    unittest.main()
