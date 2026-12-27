"""CPU-only regression tests for the Colab restart and H11 isolation helper."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import colab_runtime as rt


class Recovery(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.env = {
            "python": "cp313",
            "torch": "2.14.1+cu130",
            "cuda": "13.0",
            "sm": "80",
            "machine": "x86_64",
            "os": "Linux",
        }
        self.wheel = (
            self.root / "runtime/wheels/cp313-torch2.14.1-cu130-sm80" / rt.WHEEL_NAME
        )
        self.wheel.parent.mkdir(parents=True)
        self.wheel.write_bytes(b"fixture")

    def test_cached_wheel_is_exact(self):
        with patch.object(rt, "WHEEL_SHA", rt.digest(self.wheel)):
            self.assertEqual(rt.wheel_for(self.root, self.env), self.wheel)
            for k in self.env:
                with self.subTest(key=k):
                    self.assertIsNone(
                        rt.wheel_for(self.root, dict(self.env, **{k: "different"}))
                    )
            self.wheel.write_bytes(b"modified")
            self.assertIsNone(rt.wheel_for(self.root, self.env))

    def test_fresh_install(self):
        calls = []

        def pip(cmd, check=False, **kwargs):
            self.assertTrue(check)
            self.assertIn(
                "torch==2.14.1+cu130\n", Path(cmd[cmd.index("-c") + 1]).read_text()
            )
            calls.append(cmd)

        with (
            patch.object(rt, "version", side_effect={"torch": self.env["torch"]}.get),
            patch.object(rt, "WHEEL_SHA", rt.digest(self.wheel)),
            patch.object(rt.subprocess, "run", side_effect=pip),
        ):
            rt.install(self.root, self.env)
            self.assertEqual(len(calls), 2)
            self.assertIn("flash-linear-attention[cuda]==0.6.2", calls[0])
            self.assertIn(str(self.wheel), calls[1])
            rt.install(self.root, dict(self.env, sm="120"))
            self.assertIn("--no-build-isolation", calls[-1])
            self.assertIn("causal-conv1d==1.7.0", calls[-1])

    def test_already_installed_still_probes(self):
        with (
            patch.object(rt, "version", return_value="present"),
            patch.object(rt, "environment", return_value=self.env),
            patch.object(sys, "argv", ["colab_runtime.py", "setup"]),
            patch.object(rt.subprocess, "run") as run,
        ):
            rt.main()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][-1], "--verify")
            self.assertTrue(run.call_args.kwargs["check"])

    def test_reference_isolation_and_pin(self):
        with self.assertRaises(ValueError):
            rt.replay_cmd(self.wheel)
        with patch.object(rt, "H11", rt.digest(self.wheel)):
            cmd = rt.replay_cmd(self.wheel)
            self.assertEqual(cmd[-1], "h11")
            self.assertIn("causal_conv1d=None,fla=None", cmd[3])
        self.assertEqual(rt.MODE["reference"], ("causal_conv1d", "fla"))
        self.assertEqual(rt.MODE["both"], ())
        self.assertEqual(rt.MODE["conv"], ("fla",))
        self.assertEqual(rt.MODE["fla"], ("causal_conv1d",))


if __name__ == "__main__":
    unittest.main()
