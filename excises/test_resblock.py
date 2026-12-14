"""Run from the repository root: python -m unittest excises.test_resblock."""

import unittest

import torch

from excises.resblock import MyLinear, ResBlk


class LayerTests(unittest.TestCase):
    @torch.no_grad()
    def test_identity_shortcut(self):
        block = ResBlk(2, 2).eval()
        block.bn2.weight.zero_()  # Isolate the shortcut from the convolution path.
        x = torch.ones(1, 2, 4, 5)
        self.assertTrue(torch.equal(block(x), x))

    @torch.no_grad()
    def test_projected_shortcut(self):
        block = ResBlk(2, 3).eval()
        block.bn2.weight.zero_()
        x = torch.ones(1, 2, 4, 5)
        y = block(x)
        self.assertEqual(tuple(y.shape), (1, 3, 4, 5))
        self.assertTrue(torch.equal(y, block.extra(x)))

    @torch.no_grad()
    def test_linear_parameters_and_output(self):
        layer = MyLinear(2, 1)
        self.assertEqual(set(dict(layer.named_parameters())), {"w", "b"})
        layer.w.copy_(torch.tensor([[2.0, 3.0]]))
        layer.b.fill_(1.0)
        result = layer(torch.tensor([[4.0, 5.0]]))
        self.assertEqual(result.tolist(), [[24.0]])
