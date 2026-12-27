"""H12 roster and paired statistics, using constructed predictions only."""

import unittest
from itertools import product

import audit_h12 as h
from h12_local import rows as local
from moss_h8_grid import PAIRS as H8
from moss_h9_grid import DEV, TRAIN
from moss_ops4_grid import FAMILIES as OPS4


def fixture():
    rows = []
    extra = {}
    for q, s, a in product(h.SPECS, h.SEEDS, h.ARMS):
        key = f"{q['id']}_{s}_{a}"
        hit = a == "Liquid-named"
        rows.append(
            {
                "id": q["id"],
                "seed": s,
                "arm": a,
                "key": key,
                "flags": "1111",
                "strict": 1,
                "quality": 1,
                "foil": 0,
            }
        )
        extra[key] = {
            "0": str(q["counts"][0] + int(not hit)),
            "1": str(q["counts"][1]),
            "order": {"margin": 1, "mass": 1},
        }
    return rows, extra


class H12(unittest.TestCase):
    def test_split(self):
        self.assertEqual(h.digest(h.SPECS), h.GRID)
        self.assertEqual(len(h.SPECS), 32)
        self.assertEqual(len({s for r in h.SPECS for s in r["variants"].values()}), 64)
        old = {n for r in DEV + TRAIN + OPS4 + H8 for n in (r[1], r[3])}
        self.assertTrue(old.isdisjoint(n for q in h.SPECS for n in q["objects"]))
        for r in h.SPECS:
            first, second = r["nouns"]
            original, rewrite = [r["variants"][k] for k in h.FORMS]
            a, b = (
                ("前一组", "后一组")
                if r["lang"] == "zh"
                else ("first group", "second group")
            )
            self.assertEqual(original.replace(a, first).replace(b, second), rewrite)
            self.assertEqual(r["prompt"], original)
        self.assertEqual(len(local()), 16)

    def test_blind(self):
        self.assertEqual(len(h.plan()), 32)
        self.assertEqual(len({k for _, k in h.plan()}), 32)
        self.assertTrue(all(r["x"] != r["y"] and "Liquid-" in k for r, k in h.plan()))

    def test_shift_is_not_exact(self):
        by, es = h.annotate(*fixture())
        scores, pairs, decision = h.compare(by, es)
        self.assertTrue(decision["keep_optional"])
        self.assertEqual(decision["Liquid"]["groups"], [16] * 4)
        self.assertEqual(decision["Liquid"]["p_two_sided"], 0.125)
        self.assertEqual(decision["Qwen"]["p_two_sided"], 1.0)
        self.assertTrue(all(r["edit"] == r["n"] for r in scores))
        self.assertTrue(
            all(r["ends"] == 0 for r in scores if r["arm"] != "Liquid-named")
        )
        self.assertEqual(
            next(
                r
                for r in pairs
                if r["metric"] == "placed"
                and r["model"] == "Liquid"
                and r["group"] == "all"
            )["win"],
            64,
        )

    def test_constant_offset(self):
        import tempfile
        from pathlib import Path

        from h12_operations import operations

        by, _ = h.annotate(*fixture())
        with tempfile.TemporaryDirectory() as d:
            rows = operations(by, Path(d))
        for r in rows:
            self.assertEqual(r["translation"], 16)
            self.assertEqual(r["exact"], 16 if r["arm"] == "Liquid-named" else 0)
            if r["field"] != "offset":
                self.assertEqual(r["mse"], 0)

    def test_loss_in_one_language(self):
        rows, extra = fixture()
        for r in rows:
            key = r["key"]
            if h.SPECS[int(r["id"][1:])]["lang"] == "zh":
                if r["arm"] == "Liquid-rows":
                    extra[key]["0"] = str(int(extra[key]["0"]) - 1)
                if r["arm"] == "Liquid-named":
                    extra[key]["order"]["margin"] = -1
        # Allow one positive example in Chinese to keep the aggregate strictly positive.
        extra["r000_13711_Liquid-named"]["order"]["margin"] = 1
        _, _, decision = h.compare(*h.annotate(rows, extra))
        self.assertGreater(decision["Liquid"]["delta"], 0)
        self.assertFalse(decision["keep_optional"])
        with self.assertRaises(ValueError):
            h.annotate(rows[:-1], extra)


if __name__ == "__main__":
    unittest.main()
