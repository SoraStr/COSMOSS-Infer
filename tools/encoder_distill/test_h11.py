"""Offline plumbing checks using real token spans and a toy transformer."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image
from tokenizers import Tokenizer
from torch import nn

import moss_h4_render as render
import moss_h11 as m
from moss_h9_grid import spans


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_embedder = nn.Identity()
        self.layers = [NS(k_norm=nn.Identity(), proj={"v": nn.Identity()})]
        self.neg_calls = 0
        self.calls = 0

    def forward(self, x, t, cond, skip_layers=None):
        self.calls += 1
        if skip_layers:
            assert skip_layers == [22] and not self.text_embedder._forward_hooks
            self.neg_calls += 1
        src = self.text_embedder(cond)
        y = torch.cat([x.flatten(2).transpose(1, 2), src], 1)
        k = self.layers[0].k_norm(y.unflatten(-1, (2, 2))).flatten(2)
        v = self.layers[0].proj["v"](y)
        return NS(sample=x + (k + v).float().mean(1)[:, :, None, None])


class Schedule:
    def __init__(self, shift):
        self.timesteps = list(range(1000, 0, -50))
        self.sigmas = [i / 1000 for i in self.timesteps] + [0.0]

    def set_timesteps(self, n, device):
        assert n == len(self.timesteps)

    def step(self, d, t, x, return_dict):
        return (x - 0.01 * d,)


class FakeJudge:
    def __init__(self):
        self.calls = 0

    def batch(self, pairs, ocr):
        self.calls += len(pairs)
        return ["2" if ocr else dict(mass=1.0, margin=1.0) for _ in pairs]


class TestH11(unittest.TestCase):
    def test_failure_restores(self):
        net = Tiny()
        with self.assertRaises(ValueError):
            m.forward(
                net,
                torch.ones(1, 4, 2, 2),
                0,
                torch.ones(1, 8, 4),
                patch={"ref": torch.ones(1, 9, 4)},
            )
        self.assertFalse(net.text_embedder._forward_hooks)

    def test_flow(self):
        torch.manual_seed(41)
        torch.set_num_threads(2)
        rows = m.grid(False)
        tok = Tokenizer.from_file(
            str(
                Path(__file__).resolve().parents[2]
                / ".tmp/Liquid-H6-MLX/assets/teacher-tokenizer.json"
            )
        )
        vals, reg = {}, {}
        for r in rows:
            t = tok.encode(m.cell.moss_text(r["prompt"]), add_special_tokens=False)
            reg[r["id"]] = m.masks(
                torch.tensor(spans(r, t.offsets, len(m.cell.PREFIX)))
            )
            vals[r["id"]] = {
                tag: torch.randn(1, len(t.ids), 4) for tag in [m.H6, m.Q, *m.TAGS]
            }
        net = Tiny()
        sched = Schedule(5)
        manifest = dict(timesteps=sched.timesteps, sigmas=sched.sigmas)
        exp = NS(
            manifest=manifest, api=NS(MOSSImageScheduler=Schedule), ctx=NS(DEVICE="cpu")
        )
        noise = torch.randn(1, 4, 2, 2)
        neg = torch.zeros(1, 10, 4)
        with (
            tempfile.TemporaryDirectory() as td,
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(m.gd, "_shape", return_value=noise.shape),
            patch.object(m.gd, "_component", return_value=None),
            patch.object(
                m.gd, "_decode", side_effect=lambda *args: Image.new("RGB", (512, 512))
            ),
            patch.object(
                m.gd, "_refine", side_effect=lambda net, y: net.text_embedder(y)
            ),
            patch.object(render, "runtime", return_value={"test": True}),
        ):
            p = Path(td)
            args = (
                exp,
                p,
                net,
                noise,
                neg,
                vals,
                reg,
                rows,
                dict(schedule=manifest),
                p,
                p,
            )
            imgs, images, sub, probes = m.execute(*args)
            self.assertEqual(len(sub), 32)
            self.assertEqual(len(json.loads(probes.read_bytes())["records"]), 16)
            self.assertEqual(net.neg_calls, 128 * 20)
            calls = net.calls
            m.execute(*args)
            self.assertEqual(calls, net.calls)
            judge = FakeJudge()
            extra = m.extras(imgs, p, judge, sub)
            m.extras(imgs, p, judge, sub)
            self.assertEqual(judge.calls, 384)
            m.pack(p / "output.zip", [images, probes, extra])
            with ZipFile(p / "output.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.namelist()), 3)
            with self.assertRaises(ValueError):
                m.execute(*args[:8], dict(schedule=manifest, changed=True), p, p)


if __name__ == "__main__":
    unittest.main()
