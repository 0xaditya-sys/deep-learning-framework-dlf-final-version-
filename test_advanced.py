import tempfile
import unittest
from pathlib import Path
import numpy as np
from littlegrad import (Tensor, Embedding, Dropout, LayerNorm, Sequential, Conv2d,
                        MaxPool2d, TransformerBlock, AdamW, cross_entropy, no_grad)
from littlegrad._kernels import matmul


class AdvancedTests(unittest.TestCase):
    def check_slope(self, objective, inputs, seed=23):
        # Compare the gradient along a random direction with a central difference.
        objective().backward()
        rng = np.random.default_rng(seed)
        for param in inputs:
            direction = rng.normal(size=param.shape)
            old = param.data
            param.data = old + 1e-5 * direction
            above = objective().data.item()
            param.data = old - 1e-5 * direction
            below = objective().data.item()
            param.data = old
            np.testing.assert_allclose(np.sum(param.grad * direction),
                                       (above - below) / 2e-5, rtol=3e-5, atol=1e-7)

    def test_batched_native_matrix_product(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(3, 2, 4, 5)).swapaxes(-1, -2)
        b = rng.normal(size=(3, 2, 4, 7))
        np.testing.assert_allclose(matmul(a, b), a @ b)
        with self.assertRaises(ValueError):
            matmul(a, b[:1])

    def test_matmul_broadcast_and_vectors(self):
        rng = np.random.default_rng(8)
        for a_shape, b_shape in [((3,), (3,)), ((3,), (2, 3, 4)), ((2, 4, 3), (3,)),
                                 ((2, 1, 4, 3), (3, 3, 2))]:
            a = Tensor(rng.normal(size=a_shape), True)
            b = Tensor(rng.normal(size=b_shape), True)
            self.check_slope(lambda: ((a @ b)**2).mean(), [a, b])

    def test_conv_and_overlapping_pool(self):
        rng = np.random.default_rng(8)
        layer = Conv2d(2, 3, 3, stride=2, padding=1, rng=rng)
        x = Tensor(rng.normal(size=(2, 2, 6, 7)), True)
        pooled = MaxPool2d(2, stride=1)
        ref = np.pad(x.data, ((0, 0), (0, 0), (1, 1), (1, 1)))
        expected = np.empty((2, 3, 3, 4))
        for i in range(3):
            for j in range(4):
                region = ref[:, :, 2*i:2*i+3, 2*j:2*j+3]
                expected[:, :, i, j] = np.einsum("nchw,ochw->no", region, layer.weight.data)
        np.testing.assert_allclose(layer(x).data, expected)
        self.check_slope(lambda: (pooled(layer(x))**2).mean(), [x, *layer.parameters()])

    def test_causality_and_transformer_gradients(self):
        rng = np.random.default_rng(3)
        block = TransformerBlock(4, 2, 6, causal=True, rng=rng)
        x = Tensor(rng.normal(size=(2, 3, 4)), True)
        labels = np.array([[1, 2, 3], [3, 2, 0]])
        self.check_slope(lambda: cross_entropy(block(x), labels), [x, *block.parameters()])
        changed = x.data.copy()
        changed[:, -1] += rng.normal(size=(2, 4))
        np.testing.assert_allclose(block(x).data[:, :-1], block(Tensor(changed)).data[:, :-1])

    def test_embedding_repeats(self):
        emb = Embedding(4, 3)
        emb(np.array([[1, 1, 3]])).sum().backward()
        np.testing.assert_array_equal(emb.weight.grad, [[0]*3, [2]*3, [0]*3, [1]*3])

    def test_train_eval_and_checkpoint(self):
        model = Sequential(LayerNorm(3), Dropout(0.5, np.random.default_rng(4)))
        x = Tensor([[1, 2, 4]] * 20)
        before = model(x).data
        model.eval()
        with no_grad():
            expected = model(x)
        self.assertFalse(expected.requires_grad)
        self.assertFalse(np.array_equal(before, expected.data))
        with tempfile.TemporaryDirectory() as f:
            path = Path(f) / 'weights.npz'
            model.save(path)
            model.layers[0].scale.data *= 0
            model.load(path)
            np.testing.assert_array_equal(model(x).data, expected.data)

    def test_adamw_with_skipped_parameter(self):
        a, b = Tensor(2, True), Tensor(2, True)
        opt = AdamW([a, b], lr=0.1, weight_decay=0.2)
        (a * 3).backward()
        opt.step()
        self.assertAlmostEqual(a.data.item(), 1.86)
        self.assertEqual(b.data.item(), 2)
        opt.zero_grad()
        (b * 3).backward()
        opt.step()
        self.assertAlmostEqual(b.data.item(), 1.86)

    def test_long_graph_and_shared_leaves(self):
        x = Tensor(1, True)
        out = x
        for _ in range(1300):
            out = out + x
        out.backward()
        self.assertEqual(x.grad.item(), 1301)
