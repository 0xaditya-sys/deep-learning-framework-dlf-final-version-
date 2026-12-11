"""Image layers with NCHW layout (batch, channel, height, width)."""
import numpy as np
from .core import Tensor
from .nn import Module


def _patches(x, size, stride, padding):
    if x.data.ndim != 4:
        raise ValueError("image input must have shape (batch, channels, height, width)")
    pad_width = ((0, 0), (0, 0), (padding, padding), (padding, padding))
    padded = np.pad(x.data, pad_width) if padding else x.data
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride]
    height, width = windows.shape[2:4]

    def backward(g):
        grad = np.zeros_like(padded)
        for i in range(size):
            for j in range(size):
                grad[:, :, i:i+height*stride:stride, j:j+width*stride:stride] += g[..., i, j]
        return (grad[:, :, padding:padding+x.shape[2], padding:padding+x.shape[3]],)

    return Tensor._result(windows, (x,), backward)


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, rng=None):
        if min(in_channels, out_channels, kernel_size, stride) < 1 or padding < 0:
            raise ValueError("invalid convolution dimensions")
        rng = np.random.default_rng() if rng is None else rng
        self.size, self.stride, self.padding = kernel_size, stride, padding
        shape = (out_channels, in_channels, kernel_size, kernel_size)
        self.weight = Tensor(rng.normal(0, np.sqrt(2 / np.prod(shape[1:])), shape), True)
        self.bias = Tensor(np.zeros((1, out_channels, 1, 1)), True)

    def forward(self, x):
        patches = _patches(x, self.size, self.stride, self.padding)
        n, channels, h, w, _, _ = patches.shape
        outputs, expected = self.weight.shape[:2]
        if channels != expected:
            raise ValueError("input channels do not match convolution weights")
        rows = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n*h*w, -1)
        filters = self.weight.reshape(outputs, -1).transpose()
        return (rows @ filters).reshape(n, h, w, outputs).transpose(0, 3, 1, 2) + self.bias


class MaxPool2d(Module):
    def __init__(self, kernel_size=2, stride=None):
        self.size = kernel_size
        self.stride = kernel_size if stride is None else stride
        if min(self.size, self.stride) < 1:
            raise ValueError("pool size and stride must be positive")

    def forward(self, x):
        patches = _patches(x, self.size, self.stride, 0)
        flat = patches.reshape(*patches.shape[:4], -1)
        winners = flat.data.argmax(axis=-1, keepdims=True)
        values = np.take_along_axis(flat.data, winners, axis=-1)[..., 0]

        def backward(g):
            grad = np.zeros_like(flat.data)
            np.put_along_axis(grad, winners, g[..., None], axis=-1)
            return (grad,)

        return Tensor._result(values, (flat,), backward)
