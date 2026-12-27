"""CPU-only invariants for recovery, blinded sampling and device comparisons."""

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from PIL import Image

import audit_h6b as b
import audit_ops32 as op
import moss_h6m
from moss_h4_data import hc
from moss_h4_pack import pack, unpack
from moss_h4_prompts import development
from moss_ops32 import moments


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(18)

    def test_selected_grid(self):
        rows = b.heldout()
        self.assertEqual(b.digest(rows), b.DATA)
        self.assertEqual(
            b.digest(Path(__file__).with_name("ACCEPTANCE_B.md")), b.PROTOCOL
        )
        self.assertEqual(len(rows), 144)
        self.assertEqual(len(b.blind_ids(rows)), 36)
        self.assertFalse(
            {q["prompt"] for q in rows} & {q["prompt"] for q in development()}
        )
        self.assertEqual(len({r["id"] for r in rows}), 144)
        self.assertTrue(all(len(r["checks"]) == 4 for r in rows))

    def test_independent_resampling(self):
        roster = []
        for k, row in enumerate(b.heldout()):
            for seed in b.SEEDS:
                for arm in ["Qwen", "H6-key"]:
                    ref = (2 + k % 3 + (seed == 5011)) / 5
                    roster.append(
                        dict(
                            id=row["id"],
                            lang=row["lang"],
                            category=row["category"],
                            arm=arm,
                            seed=seed,
                            score=ref if arm == "Qwen" else 0.8 * ref,
                        )
                    )
        out = b.compare(roster)
        np.testing.assert_allclose(out["ratio"]["ci95"], [80, 80])
        np.testing.assert_allclose(out["margin"]["ci975"], [0, 0], atol=1e-13)
        with self.assertRaises(ValueError):
            b.compare(roster[:-1])

    def test_blinding(self):
        # Pure placeholder pixels test the report layout and decoding only.
        f = io.BytesIO()
        Image.new("RGB", (4, 4)).save(f, format="PNG")
        rows = b.heldout()
        sample = b.blind_ids(rows)
        images = {
            r["id"] + "_1709_" + a: f.getvalue()
            for r in sample
            for a in ("Qwen", "H6-key")
        }
        labels = "\n".join(r["id"] + " 11111 11111" for r in sample)
        records = [
            dict(
                id=r["id"],
                category=r["category"],
                lang=r["lang"],
                arm=a,
                seed=1709,
                key=r["id"] + "_1709_" + a,
                ref=r["text"],
                quality=1,
                score=1,
                flags="1111",
            )
            for r in sample
            for a in ("Qwen", "H6-key")
        ]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            b.blind(folder, rows, images)
            self.assertEqual(len(list(folder.glob("blind-*.jpg"))), 9)
            label = folder / "labels.txt"
            label.write_text(labels)
            report = b.reveal(folder, records, label)
            self.assertEqual(report["agreement"], 1.0)
            self.assertEqual(report["assistant"]["ratio"]["value"], 100.0)
            label.write_text(labels.splitlines()[0])
            with self.assertRaises(ValueError):
                b.reveal(folder, records, label)

    def test_read_subset(self):
        seen = []

        def read(name, shard):
            seen.append((name, shard.key))
            return torch.tensor(shard.ids).repeat_interleave(5).view(-1, 1)

        ds = NS(
            sizes={i: 5 for i in range(8)},
            meta=[NS(body=np.ones(5, bool)) for _ in range(8)],
            regions=[np.eye(2, 5, dtype=bool) for _ in range(8)],
            shards={
                "dev": [
                    NS(key="partial", ids=[0, 1, 2]),
                    NS(key="partial2", ids=[5, 3, 4]),
                    NS(key="unused", ids=[6, 7]),
                ]
            },
            _read=read,
        )
        rows = moss_h6m.block_bank(ds, [[0, 2, 3, 5]], "cpu")
        self.assertEqual({k for _, k in seen}, {"partial", "partial2"})
        self.assertEqual(set(rows.data), {0, 2, 3, 5})
        for i in rows.data:
            self.assertEqual(set(rows.data[i]), set(hc.WIDTHS))
            for row in rows.data[i].values():
                self.assertTrue((row == i).all())
            self.assertEqual(rows.pools[i].shape, (3, 5))
            np.testing.assert_allclose(rows.pools[i].sum(-1), 1.0)
        with self.assertRaises(ValueError):
            moss_h6m.block_bank(ds, [[1, 1, 0, 3]], "cpu")

    def test_scene_decomposition(self):
        p = torch.randn(144, 12, 4, 5, 3, 17)
        p[:, :, :, 1] = p[:, :, :, 0]
        p[:, :, :, 2] = p[:, :, :, 0].mean(1, keepdim=True)
        q = moments(p.flatten(0, 1))
        self.assertLess(op.check_moments(q), 1e-10)
        np.testing.assert_allclose(q[:, :, :, 0, 3], 0, atol=1e-12)
        np.testing.assert_allclose(q[:, :, 1, 1, 3], 0, atol=1e-12)
        np.testing.assert_allclose(q[:, :, 2, 1, 3], q[:, :, 2, 1, 0], atol=1e-12)
        z = q.copy()
        z[0, 0, 0, 0, 1] += 1
        with self.assertRaises((AssertionError, ValueError)):
            op.check_moments(z)

    def test_packed_rows(self):
        p = pack(torch.randn(83, 4096).bfloat16(), chunk=17)
        ix = torch.tensor([4, 4, 25, 42, 43, 61])
        self.assertTrue(torch.equal(unpack(p, ix), unpack(p)[ix]))


if __name__ == "__main__":
    unittest.main()
