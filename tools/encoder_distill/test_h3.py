"""H3 offline tests. CPU-only, independent of downloaded models and Google Drive."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

import moss_h3 as runner
import moss_h3_design as design
import moss_h3_math as math3
import moss_h3_report as rep
from moss_h3_data import DESIGN
from moss_h23_backend import Reader
from moss_h23_data import cell, sha
from test_h23 import fixture

CFG = {
    "source": {
        "pairs": "1ac4634ce30b1c1b35d38f5bd376de5b471b3a8d7e276161aeb8084a789448b4",
        "quads": "b276795808f550c0841c5bc0660e38588f102a6655bcf35347ae7e7d9f6656c3",
    }
}


class H3Test(unittest.TestCase):
    def test_cpu_roundoff_only_in_secondary_bounds(self):
        rows = [{"delta": 0.125, "cross_high": 0.125, "edit_low": 1e-20}]

        def payload(**fields):
            return rep.csv_bytes([{**rows[0], **fields}])

        rep.verify_table("contrasts", rows, payload(cross_high=np.nextafter(0.125, 1)))
        for bad in (
            payload(cross_high=0.123),
            payload(edit_low=-1e-20),
            payload(delta=np.nextafter(0.125, 1)),
            rep.csv_bytes(rows * 2),
        ):
            with self.assertRaises(ValueError):
                rep.verify_table("contrasts", rows, bad)

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(31)
        torch.set_num_threads(2)
        cls.rows = design.generate(CFG)

    def test_design(self):
        self.assertEqual(DESIGN, sha(self.rows))
        for key, part in self.rows.items():
            self.assertEqual(len(part), 768)
            if not key.endswith("json"):
                continue
            for x, y in zip(part, self.rows[key.replace("json", "linear")], strict=True):
                self.assertEqual(design.linearize(x["prompt"], x["language"]), y["prompt"])
                self.assertEqual(
                    [design.value(x, i) for i in [0, 1]], [design.value(y, i) for i in [0, 1]]
                )

    def test_calibration(self):
        cube = torch.randn(4, 4, 12, 2, dtype=torch.float64)
        r = math3.corrections(cube.flatten(0, 2))
        for name, field in r.items():
            self.assertTrue(torch.isfinite(field).all(), name)
        for e, s in [(0, 1), (3, 0), (1, 11)]:
            mask = [k for k in range(4) if k != e]
            scenes = [k for k in range(12) if k != s]
            i = 3 * 48 + e * 12 + s
            torch.testing.assert_close(r["A_to_target"][i], cube[0, mask][:, scenes].mean((0, 1)))
            torch.testing.assert_close(r["loo_same"][i], cube[3, e, scenes].mean(0))
            torch.testing.assert_close(r["other_template"][i], cube[1, mask][:, scenes].mean((0, 1)))
            changed = cube.clone()
            changed[:, :, s] += 1e8
            changed[:, e] += 1e9
            t = math3.corrections(changed.flatten(0, 2))
            for k in set(r) - {"loo_same"}:
                torch.testing.assert_close(r[k][i], t[k][i])

    def test_identity_and_zero(self):
        p = torch.randn(192, 4, 10, 3, 8)
        p[:, :, 1] = p[:, :, 0]
        p[:, :, 2] = 0
        p[:, :, 3] = -p[:, :, 0]
        fields = math3.statistics(p)
        for vals in fields.values():
            np.testing.assert_allclose(vals["loss"][:, 0], 0)
            np.testing.assert_allclose(vals["loss"][:, 1], vals["zero"][:, 1])
            np.testing.assert_allclose(vals["loss"][:, 2], 4 * vals["zero"][:, 2])
        p[:, 3, 4] += 0.125
        for i in [1, 55, 191]:
            for j in [1, 4, 9]:
                for ref, order in zip(
                    math3.differences(p[i, :, j], p[i, :, 0]), ["first", "second"], strict=True
                ):
                    d = math3.statistics(p)[order]
                    self.assertAlmostEqual(float(ref), float(d["loss"][i, j - 1]), places=4)

    def test_readout(self):
        ds, bank, models, _ = fixture()

        class Text(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4096, 12)

            def forward(self, x, rope):
                return self.proj(x) + rope

        rope = lambda h, w, n, dev: torch.ones(1, h * w + n, 1, device=dev)
        net = Reader(Text().eval().bfloat16(), rope, auto=False)
        with torch.no_grad():
            out, active, pools, which, alt = runner.read_batch(
                net, ds, bank, models, {2: bank.data[2]["teacher"]}, [2, 5]
            )
            self.assertEqual(out.shape, (2, 9, 5))
            self.assertEqual(which, [2])
            torch.testing.assert_close(alt[0], pools[0, 0])
            self.assertEqual(active[0][-1], 0)
            torch.testing.assert_close(pools[:, 1], pools[:, -1])
            self.assertIsNone(runner.read_batch(net, ds, bank, models, {}, [6])[-1])

    def test_end_to_end(self):
        rows = {
            **self.rows,
            "real": [
                {
                    "kind": "anonymous",
                    "idx": i,
                    "group": f"real-{i}",
                    "scene": -1,
                    "side": 0,
                    "language": "zh",
                }
                for i in range(1626)
            ],
        }
        ds = NS(groups={}, sizes={}, meta=[], rows=[])
        for k, rs in rows.items():
            groups = {}
            for row in rs:
                i = len(ds.rows)
                ds.sizes[i] = 16
                ds.meta.append(NS(body=np.ones(16, bool)))
                ds.rows.append(dict(row, cohort=k))
                groups.setdefault(row["group"], []).append(i)
            ds.groups[k] = list(groups.values())

        def fake(reader, ds, bank, models, solo, ids):
            n = len(ids)
            real = ds.rows[ids[0]]["cohort"] == "real"
            sel = [i for i in ids if runner.selected(ds.rows[i])]
            reader.counts["single"] += n * 10 + len(sel)
            pool = None if real else torch.randn(n, 10, 3, 8)
            return (
                torch.ones(n, 9, 5),
                [[0] * 9] * n,
                pool,
                sel,
                torch.randn(len(sel), 3, 8) if sel else None,
            )

        with tempfile.TemporaryDirectory() as td, patch.object(runner, "read_batch", fake):
            manifest = {"inputs": {"design": DESIGN}, "arms": list(runner.ALL)}
            root = Path(td) / cell.signature(manifest)
            cell.record(root / "manifest.json", manifest)
            for key, groups in runner.parts(ds):
                net = NS(counts={"single": 0})
                doc = runner.evaluate_block(net, ds, None, None, {}, groups)
                doc.update(
                    key=key,
                    run=root.name,
                    execution={
                        "part": key,
                        "counts": net.counts,
                        "seconds": 1,
                        "peak_gib": 2,
                        "paths": [],
                        "fallbacks": [],
                    },
                )
                path = root / "parts" / (key + ".json.gz")
                runner.write_part(path, doc, key, root.name, ds, groups)
                with self.assertRaises(ValueError):
                    runner.read_part(path, key, "wrong", ds, groups)
            result = runner.output(root, ds)
            res = rep.audit(result)
            self.assertEqual(res["primary"]["n"], 384)
            self.assertEqual(res["segments"], 17)
            path.write_bytes(b"invalid")
            with self.assertRaises(OSError):
                runner.output(root, ds)


if __name__ == "__main__":
    unittest.main()
