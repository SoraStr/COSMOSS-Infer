import io
import json
import tempfile
import unittest
from pathlib import Path

import audit_h7 as h
from audit_h7local import plan
from liquid_binding import prompt
from liquid_poster import template
from moss_h7_format import rewrite
from moss_h7_grid import BINDINGS, POSTERS
from PIL import Image


class Tests(unittest.TestCase):
    def test_interventions(self):
        self.assertEqual(h.digest(h.roster()), h.GRID)
        self.assertEqual(h.digest(h.HERE / "H7_PROTOCOL.md"), h.PROTOCOL)
        for r in h.roster():
            a, b = r["prompt"], r["alternate"]
            self.assertEqual(rewrite(a), b)
            self.assertEqual(rewrite(b), b)
            if r["text"]:
                x, y = json.loads(a), json.loads(b)
                self.assertIn("one line", y["items"][0]["caption"])
                x["items"][0].pop("caption")
                y["items"][0].pop("caption")
                self.assertEqual(x, y)
            else:
                for check in r["checks"][2:]:
                    if r["lang"] == "en":
                        self.assertIn(check[:-1].split()[-1], b)
        for text in [
            "hello",
            "{bad JSON",
            '{"items":[{"text":"单行","caption":"单行"}]}',
            "「两个球和三个桶，前者全是蓝色，后者全是绿色。」",
        ]:
            self.assertEqual(text, rewrite(text))

    def test_deployed_templates(self):
        for r in h.roster():
            i, x, y = r["family"], r["x"], r["y"]
            if r["text"]:
                t = POSTERS[i]
                actual = template(t[x], t[2], t[3], t[4], bool(y))
            else:
                t = BINDINGS[i]
                e = int(r["lang"] == "en")
                actual = prompt(
                    r["lang"],
                    (t[8 + x], t[4 + 2 * y + e], t[e]),
                    (t[9 - x], t[6 - 2 * y + e], t[2 + e]),
                )
            self.assertEqual(actual, r["alternate"])
        with self.assertRaises(ValueError):
            prompt("zh", (8, "绿色", "个球"), (3, "蓝色", "个碗"))

    def test_pairs(self):
        fixture = []
        for r in h.roster():
            for seed in h.SEEDS:
                for arm in h.ARMS:
                    success = int(arm == "H7-fmt" or not r["x"])
                    fixture.append(
                        {
                            **r,
                            "seed": seed,
                            "arm": arm,
                            "strict": success,
                            "score": success,
                            "flags": "1111" if success else "0000",
                            "exact": success,
                            "ocr": r["text"],
                        }
                    )
        groups = h.observations(fixture)
        self.assertEqual(len(groups), 192)
        self.assertEqual(groups[0]["x_both"], 0)
        self.assertEqual(groups[0]["y_both"], 0.5)
        stats, contrasts, _, primary, average = h.results(groups)
        for task in ("layout", "binding"):
            self.assertTrue(primary[task]["advance"])
            self.assertEqual(primary[task]["lo"], 0.5)
            self.assertEqual(primary[task]["holm"], 0.015625)
        self.assertEqual(average["H7-fmt"], 1.0)
        self.assertEqual(
            [
                r["diff"]
                for r in contrasts
                if r["contrast"] == "difference" and r["metric"] == "strict"
            ],
            [0.5] * 4,
        )
        self.assertEqual(
            [r["n"] for r in stats if r["metric"] == "four" and r["arm"] == "H6-key"],
            [16, 32, 16, 16],
        )
        with self.assertRaises(ValueError):
            h.observations(fixture[:-1])
        with self.assertRaises(ValueError):
            h.observations(fixture[:-1] + fixture[:1])

    def test_blind(self):
        a, b = h.review_plan(), plan()
        self.assertEqual((len(a), len(b)), (36, 24))
        self.assertFalse({r["id"] for r, _ in a} & {r["id"] for r, _ in b})
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, format="PNG")
        for sample, seed in [(a, 2371), (b, 8179)]:
            with tempfile.TemporaryDirectory() as d:
                values = {
                    f"{r['id']}_{seed}_{arm}": buf.getvalue()
                    for r, arms in sample
                    for arm in arms
                }
                h.blind(Path(d), values, sample, seed)
                self.assertEqual(len(list(Path(d).glob("*.jpg"))), len(sample) // 6)


if __name__ == "__main__":
    unittest.main()
