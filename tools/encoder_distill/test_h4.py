"""Synthetic tests use randomly generated vectors. No network, Colab or trained models."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

import moss_h4_train as t
from moss_h4_model import Config, Decoder, fit_prior, objective, role_ids


def toy(arm="hybrid", causal=True):
    c = Config(
        variant=arm,
        width=32,
        depth=2,
        heads=4,
        mlp=64,
        taps=3,
        hidden=12,
        output=28,
        causal=causal,
    )
    bank = t.Bank.__new__(t.Bank)
    bank.device = "cpu"
    bank.info = []
    bank.splits = dict(train=[], dev=[])
    bank.seqs = []
    roles = []
    off = 0
    for i in range(32):
        n = 12 + i % 5
        k = "train" if i < 20 else "dev"
        bank.splits[k].append(i)
        bank.seqs.append((off, n))
        off += n
        roles.append(role_ids(n))
        bank.info.append(
            ("natural" if i % 4 < 2 else "joint", ("zh", "en")[i % 2], "mock", i)
        )
    bank.dev = {i: p for p, i in enumerate(bank.splits["dev"])}
    bank.seq = np.array(bank.seqs)
    bank.role = torch.cat(roles)
    bank.edit = bank.role == 0
    bank.train = torch.arange(off) < bank.seqs[20][0]
    bank.x = torch.randn(off, 36).bfloat16()
    bank.y = torch.randn(off, 28).bfloat16()
    bank.token = torch.randint(99, (off,))
    bank.freq = torch.bincount(bank.token[bank.train], minlength=99)
    table = torch.randn(99, 28).bfloat16()
    model = Decoder(c)
    fit_prior(model, bank.y, bank.role, bank.token, table, bank.train, 32)
    return bank, model, table


class H4(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)

    def test_isolation(self):
        bank, net, table = toy()
        before = {k: v.clone() for k, v in net.named_buffers()}
        bank.y[~bank.train] = 100
        fit_prior(net, bank.y, bank.role, bank.token, table, bank.train, 32)
        for k, v in net.named_buffers():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        x, a, r, v, *_ = bank.batch([0, 5, 8], table, "hybrid")
        net.eval()
        p = net(x, a, r, v)
        x[:, 8:] = 777
        a[:, 8:] = -555
        torch.testing.assert_close(p[:, :8], net(x, a, r, v)[:, :8])

    def test_real_shapes(self):
        net = Decoder(Config(depth=1)).eval()
        x = torch.randn(2, 12, 6144).bfloat16()
        a = torch.randn(2, 12, 4096).bfloat16()
        p = net(x, a, role_ids(12).repeat(2, 1))
        self.assertEqual(p.shape, (2, 12, 4096))

    def test_ablation_and_padding(self):
        for name in ("lex", "liquid", "hybrid"):
            bank, net, table = toy(name)
            net.eval()
            x, a, r, v, y, edit, _ = bank.batch([0, 9], table, name)
            self.assertEqual(x is None, name == "lex")
            self.assertEqual(a is None, name == "liquid")
            out = net(x, a, r, v)
            single = net(*bank.batch([0], table, name)[:4])
            torch.testing.assert_close(out[0, :12], single[0], rtol=1e-4, atol=1e-5)
            loss = objective(out, y, v, r, edit)
            loss.backward()
            self.assertTrue(
                all(
                    p.grad is None or torch.isfinite(p.grad).all()
                    for p in net.parameters()
                )
            )

    def test_interruption(self):
        bank, net, table = toy()
        opts = NS(tokens=90, epochs=3, lr=0.002, interval=1)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prior = dict(net.named_buffers())

            def run(where):
                return t.fit(root / where, bank, table, net.c, opts, 42, prior)

            expected = run("full")
            fn = t.evaluate
            cnt = []

            def interrupt(*a, **kw):
                cnt.append(1)
                if len(cnt) == 2:
                    raise KeyboardInterrupt
                return fn(*a, **kw)

            with (
                patch.object(t, "evaluate", interrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                run("resume")
            actual = run("resume")
            self.assertEqual(actual["dev"], expected["dev"])
            self.assertEqual(run("resume"), actual)

    def test_plans(self):
        sizes = np.random.default_rng(42).integers(11, 222, 1024)
        for exact in (True, False):
            order = t.plan(sizes, list(range(1024)), 256, 42, exact)
            self.assertEqual(sorted(sum(order, [])), list(range(1024)))
            self.assertTrue(all(len(g) * max(sizes[g]) <= 256 for g in order))
            if exact:
                self.assertTrue(all(len(set(sizes[g])) == 1 for g in order))


if __name__ == "__main__":
    unittest.main()
