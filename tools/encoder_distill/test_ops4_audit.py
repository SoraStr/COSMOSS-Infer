import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import audit_ops4 as a


class Checks(unittest.TestCase):
    def test_pairing(self):
        for h9 in (True, False):
            for ix, mode in enumerate(["correct", "offset", "missing"]):
                samples = a.grid(False) if h9 else a.roster()
                entries = []
                answers = {}
                arms = a.H9ARMS if h9 else a.ARMS
                for tag in arms:
                    for r in samples:
                        k = r["id"] + "_" + tag
                        entries.append(
                            dict(
                                id=r["id"],
                                key=k,
                                flags="1111",
                                quality=1,
                                strict=1,
                                lang=r["lang"],
                                arm=tag,
                            )
                        )
                        answers[k] = {
                            "0": "?" if ix == 2 else str(r["counts"][0] + ix),
                            "1": str(r["counts"][1]),
                            "order": dict(margin=1, mass=1),
                        }
                lookup = a.enrich(entries, answers, samples)
                with (
                    tempfile.TemporaryDirectory() as td,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    root = Path(td)
                    a.metrics({"arms": arms}, lookup, root)
                    with (root / "scores.csv").open() as f:
                        for v in csv.DictReader(f):
                            n = len(samples)
                            self.assertEqual(
                                int(v["edit"]), n if mode != "missing" else 0
                            )
                            self.assertEqual(
                                int(v["ends"]), n if mode == "correct" else 0
                            )

    def test_review(self):
        for h9 in (False, True):
            p = a.plan(h9)
            self.assertEqual(len({k for _, k in p}), 48)
            self.assertEqual(sum(r["lang"] == "zh" for r, _ in p), 24)
            self.assertEqual(sum(r["counts"] == [2, 3] for r, _ in p), 24)
            self.assertEqual(sum(r["counts"] == [3, 2] for r, _ in p), 24)


if __name__ == "__main__":
    unittest.main()
