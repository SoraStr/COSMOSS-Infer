import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

import moss_h9 as h
from moss_h9_grid import grid, spans
from moss_h9_model import TAGS, Controller, label_loss
from moss_ops4_grid import FORMS, quads

BASE = Path(__file__).resolve().parents[2] / ".tmp" / "Liquid-H6-MLX" / "assets"


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(622)
        torch.set_num_threads(2)
        self.h = torch.randn(4, 15, 512)
        self.y = torch.randn(4, 15, 4096)
        self.m = torch.ones(4, 15, 1)
        self.l = torch.zeros(4, 15, 3, dtype=torch.long)
        self.l[:, 3:6] = torch.tensor([1, 1, 1])
        self.l[:, 7:11] = torch.tensor([2, 1, 2])
        self.x = (self.h, self.y, self.m, torch.zeros(4, 15, dtype=torch.long), self.l)

    def test_effects(self):
        x = torch.tensor([[2, 2], [2, 3], [3, 2], [3, 3]])
        self.assertEqual(
            h.differences(x).tolist(), [[1, 0], [1, 0], [0, 1], [0, 1], [0, 0]]
        )
        x[-1, 0] += 1
        self.assertEqual(h.differences(x)[-1].tolist(), [1, 0])

    def test_equal(self):
        self.assertEqual(len({h.nparams(Controller(k)) for k in TAGS}), 1)
        for k in TAGS:
            net = Controller(k)
            p, z = h.apply(net, self.x)
            self.assertTrue(torch.equal(p, self.y))
            loss = p.square().mean() + label_loss(z, self.l)
            loss.backward()
            self.assertGreater(net.up.weight.grad.norm().item(), 0)
            self.assertTrue(
                all(
                    t.grad is not None and torch.isfinite(t.grad).all()
                    for t in net.parameters()
                )
            )
            with self.assertRaises(ValueError):
                net(self.h, self.y, self.m, None if k == "H9-B" else self.l)

    def test_no_leaks(self):
        for k in TAGS:
            net = Controller(k).eval()
            torch.nn.init.normal_(net.up.weight)
            a = h.apply(net, self.x)[0]
            if k == "H9-B":
                b = h.apply(net, self.x, swap=True)[0]
                self.assertTrue(torch.equal(a[:, 6:], b[:, 6:]))
                self.assertFalse(torch.equal(a[:, 3:6], b[:, 3:6]))
            else:
                b = h.apply(net, (*self.x[:-1], self.l * 0))[0]
                self.assertTrue(torch.equal(a, b))
            change = self.h.clone()
            change[:, 9] += 1.0
            b = h.apply(net, (change, *self.x[1:]))[0]
            self.assertEqual(torch.equal(a[:, :9], b[:, :9]), k == "H9-D")

    def test_grid(self):
        tr, dev = grid(True), grid(False)
        self.assertEqual((len(tr), len(dev)), (768, 64))
        sets = [
            {n for r in rows for n in r["objects"]} for rows in [tr, dev, h.roster()]
        ]
        self.assertTrue(all(not sets[i] & sets[j] for i in range(3) for j in range(i)))
        self.assertEqual(len({r["prompt"] for r in tr + dev}), 832)
        self.assertEqual(len(quads()), 12)
        for rows in (tr, dev, h.roster()):
            for i in range(0, len(rows), 4):
                self.assertEqual(
                    [r["counts"] for r in rows[i : i + 4]],
                    [[2, 2], [2, 3], [3, 2], [3, 3]],
                )

    @unittest.skipUnless(BASE.is_dir(), "MLX assets")
    def test_actual_tokens(self):
        t = Tokenizer.from_file(str(BASE / "teacher-tokenizer.json"))
        for rows in (grid(True), grid(False), h.roster()):
            for i in range(0, len(rows), 4):
                lengths = []
                for q in rows[i : i + 4]:
                    tok = t.encode(
                        h.cell.moss_text(q["prompt"]), add_special_tokens=False
                    )
                    labels = spans(q, tok.offsets, len(h.cell.PREFIX))
                    self.assertEqual({r[0] for r in labels}, {0, 1, 2})
                    seq = (
                        [
                            len(
                                t.encode(
                                    h.cell.moss_text(q["variants"][f]),
                                    add_special_tokens=False,
                                ).ids
                            )
                            for f in FORMS
                        ]
                        if "variants" in q
                        else [len(tok.ids)]
                    )
                    if len(seq) > 1:
                        self.assertEqual(seq[1], seq[2])
                    lengths.append(tuple(seq))
                self.assertEqual(len(set(lengths)), 1)
        net = h.b.Decoder(h.b.Config()).eval()
        net.load_state_dict(load_file(str(BASE / "weights" / "decoder.safetensors")))
        buf = []
        hook = net.norm.register_forward_hook(lambda m, args, y: buf.append(y))
        tensors = load_file(str(BASE / "weights" / "parity.safetensors"))
        x = tensors["0_liquid"]
        a = tensors["0_lex"]
        role = h.role_ids(len(x))
        with torch.no_grad():
            y = net(x[None], a[None], role[None])
        hook.remove()
        self.assertEqual(len(buf), 1)
        self.assertTrue(
            torch.equal(Controller("H9-C")(buf[0], y, net.magnitude[role])[0], y)
        )


if __name__ == "__main__":
    unittest.main()
