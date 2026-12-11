import tempfile
import unittest
from pathlib import Path
import numpy as np
from littlegrad import Tensor, Linear, Sequential, SGD, cross_entropy, mse
from littlegrad._kernels import matmul


class FrameworkTests(unittest.TestCase):
    def test_native_matmul(self):
        x = np.arange(15.).reshape(3, 5).T
        y = np.arange(12.).reshape(3, 4)
        np.testing.assert_allclose(matmul(x, y), x @ y)
        with self.assertRaises(ValueError):
            matmul(y, x)

    def test_gradients(self):
        rng = np.random.default_rng(12)
        x = Tensor(rng.normal(size=(4, 3)), True)
        layer = Linear(3, 3, rng)
        labels = [1, 0, 1, 2]

        def objective():
            a = layer(x).relu()
            return cross_entropy(a + a, labels)  # one node contributes twice

        objective().backward()
        for p in (x, *layer.parameters()):
            numerical = np.zeros_like(p.data)
            for index in np.ndindex(p.data.shape):
                old = p.data[index]
                p.data[index] = old + 1e-5
                above = objective().data.item()
                p.data[index] = old - 1e-5
                below = objective().data.item()
                p.data[index] = old
                numerical[index] = (above - below) / 2e-5
            np.testing.assert_allclose(p.grad, numerical, atol=1e-7)

    def test_learning_and_saving(self):
        model = Sequential(Linear(1, 1, np.random.default_rng(1)))
        opt = SGD(model.parameters(), lr=0.1)
        x = Tensor([[-1], [0], [1]])
        for _ in range(120):
            opt.zero_grad()
            mse(model(x), 3*x.data + 2).backward()
            opt.step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'line.npz'
            model.save(path)
            copy = Sequential(Linear(1, 1))
            copy.load(path)
            np.testing.assert_array_equal(copy(x).data, model(x).data)
            self.assertAlmostEqual(copy(Tensor([[4]])).data.item(), 14., places=5)


if __name__ == "__main__":
    unittest.main()
