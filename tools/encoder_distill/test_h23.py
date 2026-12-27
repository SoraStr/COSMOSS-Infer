"""CPU tests for the audit core. No trained weights, internet access or Drive required."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

import moss_h23 as driver
import moss_h23_data as data
import moss_h23_lowp as lowp
import moss_h23_scores as scores
from moss_h2_response import differences
from moss_h23_backend import MODES, Reader
from moss_h23_measure import measure_block


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_identity_and_parity(self):
        for n in (2, 4):
            p = torch.randn(3, n, len(MODES), 10, n // 2 + 1, 32)
            res = scores.response_stats(p)
            for i in range(3):
                for m in range(len(MODES)):
                    for k in range(9):
                        ref = differences(p[i, :, m, k + 1], p[i, :, m, 0])
                        for v, w in zip(ref, res.values()):
                            self.assertAlmostEqual(float(v), w["loss"][i, m, k], places=5)
                            self.assertTrue(
                                np.allclose(w["fixed"], w["drift"] + w["reference"] + w["cross"])
                            )
            self.assertEqual(res["first"]["drift"][:, scores.REF].sum(), 0)

    def test_difference_can_change_sign(self):
        # Equal low precision endpoints can mask a real discrepancy that appears in FP32.
        p = torch.ones(1, 4, 5, 10, 3, 8)
        p[:, 3, :, 6] += 0.125
        p[:, 3, 0, 7] += 0.25
        d = scores.response_stats(p)["second"]["loss"][0]
        self.assertGreater(d[2, 5] - d[2, 6], 0)
        self.assertLess(d[0, 5] - d[0, 6], 0)

    def test_data(self):
        cfg = {
            "source": dict(
                pairs="1ac4634ce30b1c1b35d38f5bd376de5b471b3a8d7e276161aeb8084a789448b4",
                quads="b276795808f550c0841c5bc0660e38588f102a6655bcf35347ae7e7d9f6656c3",
            )
        }
        old, blocked = data.legacy(cfg)
        new = data.fresh(blocked)
        self.assertEqual((len(old), len(new)), (1536, 384))
        self.assertTrue(all(r["split"] == "dev" for r in old + new))
        with self.assertRaises(ValueError):
            data.fresh({data.mc._fingerprint(new[1]["prompt"])})

    def test_nvfp4(self):
        # Decode against a second implementation that never swizzles the scale matrix.
        x = torch.randn(256, 256)
        enc = lowp.pack4(x)
        y = lowp.unpack(enc, "nvfp4")
        b = x.view(256, 16, 16)
        q = x.abs().max() / 2688
        s = (b.abs().amax(-1, keepdim=True) / (6 * q)).clamp(2**-9, 448).to(torch.float8_e4m3fn).float() * q
        lut = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        target = (b.abs() / s).unsqueeze(-1)
        dist = (target - lut).abs()
        best = dist.amin(-1)
        self.assertTrue(torch.allclose((b.abs() / s - y.view_as(b).abs() / s).abs(), best, atol=1e-6))
        self.assertLess(float((x - y).norm() / x.norm()), 0.12)

    def test_shared_and_context(self):
        by = {}
        for j in range(12):
            y = np.zeros((4, 10, 3, 4))
            y[1, 1] = 1
            y[1, 2] = j - 5.5
            by[j] = y
        out = scores.shared_summary({("en", "probe"): by})
        self.assertEqual(out[0]["loo_skill"], 1)
        self.assertLess(out[1]["loo_skill"], 0)
        self.assertIsNone(out[2]["loo_skill"])

    def test_actual_module_and_checkpoint(self):
        # Small fake text reader, but real E1 and residual head architectures.
        ds, bank, models, gs = fixture()

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4096, 16)

            def forward(self, x, rope):
                return self.proj(x) + rope

        rope = lambda h, w, n, device: torch.arange(h * w + n, device=device).float()[None, :, None] / 1000
        net = Reader(Net().eval().bfloat16(), rope)
        with torch.no_grad():
            for groups in gs:
                rec, extra = measure_block(net, ds, bank, models, groups)
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / "data.npz"
                    driver.save(p, rec, extra, ds, groups, "fixture")
                    val, _ = driver.load(p, ds, groups, "fixture")
                    self.assertEqual(val["samples"], rec["samples"])
                    with self.assertRaises(ValueError):
                        driver.load(p, ds, groups, "other")
                    with self.assertRaises(FileExistsError):
                        driver.save(p, rec, extra, ds, groups, "fixture")
            self.assertTrue(rec["samples"])
            for k in MODES:
                a = [r["raw_sse"] for r in rec["samples"] if r["arm"] == "H2-0" and r["mode"] == k]
                b = [r["raw_sse"] for r in rec["samples"] if r["arm"] == "E-json" and r["mode"] == k]
                self.assertEqual(a, b)
            old = net.execute

            def fail(x):
                v = old(x)
                v["fp16_same"][0, 0, 0] = float("inf")
                return v

            net.execute = fail
            out, _ = measure_block(net, ds, bank, models, gs[0])
            self.assertEqual(set(out["missing_fp16"]), {"p", "q"})
            self.assertEqual({r["mode"] for r in out["events"]}, set(MODES) - {"fp16_same"})


def fixture():
    config = {
        "version": data.mix.VERSION,
        "label": "E1-scalar",
        "layers": list(data.mf.TAPS),
        "head": dict(
            version="residual-v1",
            variant="dense",
            width=512,
            k=2,
            experts=8,
            buckets=32768,
            in_dim=1024,
            out_dim=4096,
        ),
    }
    base = data.mix._model(config, data.cell.Adapter)
    models = {a: data.heads._build(torch, base, a).eval() for a in data.ARMS}
    for a, m in models.items():
        expected = 0 if a == "H2-0" else 5022603 if a in data.heads.CROSS else 4661515
        assert sum(p.numel() for p in m.parameters() if p.requires_grad) == expected
        if a != "H2-0":
            for seq in m.branches.values() if m.split else [m.dense]:
                torch.nn.init.normal_(seq[-1].weight, std=0.001)
    ds = NS(rows=[], meta=[], sizes={}, regions=[])
    bank = NS(meta=[], data={}, pools=[])
    for i in range(7):
        n = 8 + i % 3
        text = "A" * n
        grid = [(j, j + 1) for j in range(n)]
        links = [(j, j, 1.0) for j in range(n)]
        meta = data.heads._metadata(text, 0, list(range(n)), grid, grid, links)
        ds.meta.append(meta)
        ds.sizes[i] = n
        group = "p" if i < 2 else "q" if i < 6 else "s"
        ds.rows.append(
            dict(
                prompt=text,
                idx=i,
                group=group,
                language="en",
                kind="fixture",
                scene=-1,
                cohort="legacy" if i < 6 else "real",
            )
        )
        regions = np.eye(n, dtype=bool)[: 1 + (group == "q")]
        ds.regions.append(regions)
        bank.meta.append(data.replace(meta, body=torch.as_tensor(meta.body)))
        bank.pools.append(data.ht.response.masks(torch, meta.body, regions, "cpu")[1] if i < 6 else None)
        bank.data[i] = dict(
            teacher=torch.randn(n, 4096).bfloat16(), liquid230=torch.randn(n, 6144).bfloat16()
        )
    return ds, bank, models, [[[0, 1], [2, 3, 4, 5]], [[6]]]


if __name__ == "__main__":
    unittest.main()
