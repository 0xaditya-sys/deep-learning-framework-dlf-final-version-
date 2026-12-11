"""Train small neural networks on a CPU."""
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from .core import Tensor, mse, cross_entropy


class Linear:
    def __init__(self, inputs, outputs, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        self.weight = Tensor(rng.normal(0, np.sqrt(2 / inputs), (inputs, outputs)), True)
        self.bias = Tensor(np.zeros((1, outputs)), True)

    def __call__(self, x):
        return x @ self.weight + self.bias

    def parameters(self):
        return (self.weight, self.bias)


class ReLU:
    def __call__(self, x):
        return x.relu()

    def parameters(self):
        return ()


class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return tuple(dict.fromkeys(p for layer in self.layers for p in layer.parameters()))

    def save(self, path):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            with temp.open("wb") as f:
                np.savez_compressed(f, **{f"p{i}": p.data for i, p in enumerate(self.parameters())})
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def load(self, path):
        params = self.parameters()
        with np.load(path, allow_pickle=False) as archive:
            keys = [f"p{i}" for i in range(len(params))]
            if set(archive.files) != set(keys):
                raise ValueError("checkpoint does not match this model")
            values = [archive[key] for key in keys]
        for param, value in zip(params, values):
            if value.shape != param.data.shape or value.dtype != np.float64:
                raise ValueError("checkpoint parameter has the wrong shape or type")
        for param, value in zip(params, values):
            param.data, param.grad = value, None


class SGD:
    def __init__(self, parameters, lr=0.01):
        self.parameters = tuple(dict.fromkeys(parameters))
        self.lr = lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

    def step(self):
        for p in self.parameters:
            if p.grad is not None:
                p.data = p.data - self.lr * p.grad
