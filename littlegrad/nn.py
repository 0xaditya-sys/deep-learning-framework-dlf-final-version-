"""Composable neural network layers and portable model weights."""
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from .core import Tensor


def _members(value):
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (list, tuple)):
        yield value
        return
    for item in value:
        yield from _members(item)


class Module:
    """Subclass and implement forward(). Assigned modules and tensors are discovered automatically."""
    training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self):
        params = []
        for value in vars(self).values():
            for item in _members(value):
                if isinstance(item, Tensor) and item.requires_grad:
                    params.append(item)
                elif hasattr(item, "parameters"):
                    params.extend(item.parameters())
        return tuple(dict.fromkeys(params))

    def train(self, mode=True):
        self.training = bool(mode)
        for value in vars(self).values():
            for item in _members(value):
                if isinstance(item, Module):
                    item.train(mode)
        return self

    def eval(self):
        return self.train(False)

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




class Linear(Module):
    def __init__(self, inputs, outputs, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        self.weight = Tensor(rng.normal(0, np.sqrt(2 / inputs), (inputs, outputs)), True)
        self.bias = Tensor(np.zeros((1, outputs)), True)

    def forward(self, x):
        y = x @ self.weight
        return y + (self.bias.reshape(-1) if x.data.ndim == 1 else self.bias)


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Flatten(Module):
    def forward(self, x):
        return x.reshape(x.shape[0], -1)


class Dropout(Module):
    def __init__(self, p=0.1, rng=None):
        if not 0 <= p < 1:
            raise ValueError("drop probability must be in [0, 1)")
        self.p = p
        self.rng = np.random.default_rng() if rng is None else rng

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        mask = self.rng.random(x.shape) >= self.p
        return x * (mask / (1 - self.p))


class Embedding(Module):
    def __init__(self, vocab_size, width, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        self.weight = Tensor(rng.normal(0, 0.1, (vocab_size, width)), True)

    def forward(self, ids):
        ids = np.asarray(ids)
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= self.weight.shape[0]):
            raise ValueError("token IDs must be integers inside the vocabulary")
        return self.weight[ids.copy()]


class LayerNorm(Module):
    def __init__(self, width, eps=1e-5):
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.scale = Tensor(np.ones(width), True)
        self.bias = Tensor(np.zeros(width), True)
        self.eps = eps

    def forward(self, x):
        if not x.shape or x.shape[-1] != self.scale.data.size:
            raise ValueError("last dimension must match LayerNorm width")
        centered = x - x.mean(-1, keepdims=True)
        variance = (centered ** 2).mean(-1, keepdims=True)
        return centered * (variance + self.eps) ** -0.5 * self.scale + self.bias
