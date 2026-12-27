"""Lightweight offline tests for the H6 matched diagnostics and parity checks."""

import json
import unittest
from collections import Counter
from unittest.mock import patch

import audit_h6mlx as mlx
import numpy as np
from h6_layout_probe import VARIANTS, rows
from h6_ops_effects import changes


class Tests(unittest.TestCase):
    def test_matched_layout(self):
        roster = rows()
        self.assertEqual(len(roster), 32)
        self.assertEqual(len({r["prompt"] for r in roster}), 32)
        self.assertEqual(
            set(Counter((r["seed"], r["above"]) for r in roster).values()), {8}
        )
        for start in range(0, len(roster), 4):
            part = roster[start : start + 4]
            self.assertEqual([r["variant"] for r in part], VARIANTS)
            self.assertEqual(len({r["seed"] for r in part}), 1)
            prompts = [json.loads(r["prompt"]) for r in part]
            styles = [p["items"][0].pop("caption").split("，") for p in prompts]
            self.assertTrue(all(p == prompts[0] for p in prompts))
            self.assertEqual(styles[0], styles[1][::-1])
            self.assertEqual(styles[2], styles[3][::-1])
            self.assertEqual(styles[0][0], styles[2][0])
            self.assertEqual([styles[0][1], styles[2][1]], ["单行", "one line"])

    def test_common_and_centered(self):
        v = np.ones((2, 2, 2, 12, 6, 3, 3, 4, 4))
        v[..., 1, 3, 3] = 0.5
        v[..., 0, :, :] = v[..., 1, :, :] + v[..., 2, :, :]
        table = changes(v)
        self.assertEqual(len(table), 162)
        for r in table:
            expect = 0 if r["component"] == "deviation" else 25
            for k in (
                "contribution_pp",
                "fixed_scene_lo",
                "fixed_scene_hi",
                "drop_one_min",
                "drop_one_max",
            ):
                self.assertAlmostEqual(r[k], expect)
        v[..., 0, 3, 3] = 0.0
        with self.assertRaises(AssertionError):
            changes(v)

    def test_mlx_shapes(self):
        header = {
            "__metadata__": {"decoder": mlx.WEIGHT, "grid": mlx.DATA},
            "b000": {"data_offsets": [0, 8192], "dtype": "BF16", "shape": [1, 4096]},
        }

        def fixture():
            h = json.dumps(header).encode()
            return len(h).to_bytes(8, "little") + h + bytes(8192)

        blob = fixture()
        with patch.object(mlx, "BUFFER", mlx.digest(blob)):
            self.assertEqual(mlx.buffers(blob), {"b000": (1, mlx.digest(bytes(8192)))})
            with self.assertRaises(ValueError):
                mlx.buffers(blob[:-1])
        header["b000"]["dtype"] = "F16"
        with (
            patch.object(mlx, "BUFFER", mlx.digest(fixture())),
            self.assertRaises(ValueError),
        ):
            mlx.buffers(fixture())


if __name__ == "__main__":
    unittest.main()
