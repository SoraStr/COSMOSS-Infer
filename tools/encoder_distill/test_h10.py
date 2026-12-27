import unittest

import torch

from moss_h10 import comb_seft_loss
from moss_h10_model import TAGS, Controller
from moss_ops4_probe import differences


class Test(unittest.TestCase):
    def test_shapes_and_zero(self):
        for tag in TAGS:
            net = Controller(tag)
            h = torch.randn(4, 18, 512)
            y = torch.randn(4, 18, 4096)
            s = torch.ones(4, 18, 1)
            p, z = net(h, y, s)
            self.assertEqual(p.shape, y.shape)
            self.assertTrue(torch.equal(p, y))
            self.assertEqual(z.shape[-1], 7)

    def test_four_corners(self):
        x = torch.zeros(4, 2, 3)
        x[0] = 0
        x[1, :, 0] = 1
        x[2, :, 1] = 1
        x[3] = x[1] + x[2]
        d = differences(x.flatten(1))
        self.assertTrue(
            torch.equal(d[0], torch.tensor([[0.0, 1, 0], [0.0, 1, 0]]).flatten())
        )
        self.assertTrue(
            torch.equal(d[1], torch.tensor([[0.0, 1, 0], [0.0, 1, 0]]).flatten())
        )
        self.assertTrue(
            torch.equal(d[2], torch.tensor([[1.0, 0, 0], [1.0, 0, 0]]).flatten())
        )
        self.assertTrue(torch.allclose(d[4], torch.zeros_like(d[4])))

    def test_loss_modes(self):
        y = torch.randn(4, 10, 4096, requires_grad=True)
        t = y.detach() + torch.randn_like(y) * 0.1

        class R:
            @staticmethod
            def refine(x):
                return x

        for mode in ("raw", "ref", "joint"):
            loss, terms = comb_seft_loss(y, t, R(), mode)
            self.assertTrue(loss.isfinite())
            self.assertTrue(terms)
            loss.backward(retain_graph=True)
            self.assertTrue(y.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
