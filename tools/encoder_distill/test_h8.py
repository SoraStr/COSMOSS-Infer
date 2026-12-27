import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import audit_h8 as h
from PIL import Image


def fixture():
    # Only the student can count when digits are used. One group is miscounted otherwise.
    rows = []
    extra = {}
    for q, seed, arm in itertools.product(h.roster(), h.SEEDS, h.ARMS):
        hit = arm in ("Liquid-both", "Liquid-digits")
        k = f"{q['id']}_{seed}_{arm}"
        rows.append(
            {
                "key": k,
                "id": q["id"],
                "seed": seed,
                "arm": arm,
                "lang": q["lang"],
                "quality": 1,
                "flags": "1111" if hit else "1011",
                "strict": int(hit),
                "score": 1.0 if hit else 0.75,
            }
        )
        extra[k] = {
            "0": str(q["counts"][0]),
            "1": str(q["counts"][1]) if hit else "0",
            "order": {"margin": 1.0, "mass": 1.0},
        }
    return h.enrich(rows, extra)


class Tests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(h.digest(h.roster()), h.GRID)
        self.assertEqual(h.digest(Path(__file__).with_name("H8_PROTOCOL.md")), h.PROTO)
        for a, b in zip(h.roster()[::2], h.roster()[1::2], strict=True):
            self.assertEqual(a["checks"], b["checks"])
            self.assertEqual(a["counts"], b["counts"])
            for q in (a, b):
                for f, s in q["variants"].items():
                    self.assertEqual(
                        any(c.isdigit() for c in s), f in ("digits", "both")
                    )
                    self.assertEqual(
                        "two rows" in s or "两排" in s, f in ("rows", "both")
                    )
                for n in q["counts"]:
                    self.assertIn(str(n), q["variants"]["digits"])

    def test_count(self):
        for s in ("none", "-1", "1+2", "2, 3", "2.0", "three", ""):
            self.assertEqual(h.integer(s), -1)
        self.assertEqual(h.integer(" 3 "), 3)

    def test_error_types(self):
        from h8_diagnostics import CATEGORIES, classify, summary

        cases = [(2, 4), (1, 4), (2, 6), (4, 2), (3, 3), (-1, 4)]
        self.assertEqual(tuple(classify(2, 4, a, b) for a, b in cases), CATEGORIES)
        errors, pairs = summary(fixture())
        self.assertEqual(len(errors), 24)
        self.assertEqual(len(pairs), 512)
        self.assertEqual(sum(r["both_correct"] for r in pairs), 128)
        for row in errors:
            self.assertEqual(sum(row[k] for k in CATEGORIES), row["n"])

    def test_contrasts(self):
        rows = fixture()
        scores, contrasts, _, decision = h.stats(rows)
        self.assertEqual(decision["digits"]["diff"], 1)
        self.assertTrue(decision["digits"]["advance"])
        self.assertEqual(decision["digits"]["holm"], 0.015625)
        self.assertFalse(decision["rows"]["advance"])
        self.assertTrue(
            all(r["diff"] == 0 for r in contrasts if r["factor"] == "interaction")
        )
        self.assertEqual(
            [
                r["hits"]
                for r in scores
                if r["metric"] == "four"
                and r["part"] == "all"
                and r["model"] == "Liquid"
            ],
            [0, 32, 0, 32],
        )
        with self.assertRaises(ValueError):
            h.cube(rows[:-1])
        with self.assertRaises(ValueError):
            h.cube(rows[:-1] + rows[:1])

    def test_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stream = io.BytesIO()
            Image.new("RGB", (8, 8)).save(stream, format="PNG")
            plan = h.review_plan()
            self.assertEqual(len({k for q, k in plan}), 48)
            h.sheets({k: stream.getvalue() for q, k in plan}, folder)
            self.assertEqual(len(list(folder.glob("*.jpg"))), 4)
            lab = folder / "visual.txt"
            lab.write_text("".join(f"{i} 0 0 - - 0\n" for i in range(48)))
            report = h.review(lab, fixture(), folder)
            self.assertEqual(report[-1]["same_count"], 24)
            self.assertEqual(report[-1]["visual_strict"], 0)
            self.assertTrue(json.dumps(report))


if __name__ == "__main__":
    unittest.main()
