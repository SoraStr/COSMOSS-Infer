import unittest
from itertools import product

from liquid_rows import prompt
from moss_h12_grid import FAMILIES, roster
from moss_ops4_grid import FAMILIES as OLD
from moss_ops4_grid import roster as old_roster


class Rows(unittest.TestCase):
    def test_both_experiments(self):
        for pairs, qs in [(FAMILIES, roster()), (OLD, old_roster())]:
            for r in qs:
                pair = pairs[r["family"]]
                lang = r["lang"]
                j = int(lang == "en")
                items = [
                    (r["counts"][i], pair[4 + 2 * i + j], pair[2 * i + j])
                    for i in range(2)
                ]
                self.assertEqual(prompt(lang, *items), r["variants"]["named"])

    def test_scope(self):
        for i, j in product(["en", "zh"], ["same", "count", "noun"]):
            a = "只茶壶" if i == "zh" else "teapots"
            b = "个信封" if i == "zh" else "envelopes"
            colour = "蓝" if i == "zh" else "blue"
            with self.assertRaises(ValueError):
                prompt(
                    i,
                    (2, colour, a),
                    (
                        4 if j == "count" else 2,
                        colour,
                        a if j == "same" else b if j == "count" else b + "!",
                    ),
                )


if __name__ == "__main__":
    unittest.main()
