"""ND tensors and reverse-mode automatic differentiation on CPU."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from ._kernels import matmul as native_matmul

_recording = ContextVar("littlegrad_recording", default=True)


@contextmanager
def no_grad():
    """Evaluate without retaining a computation graph."""
    token = _recording.set(False)
    try:
        yield
    finally:
        _recording.reset(token)


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    return grad.sum(axis=axes, keepdims=True) if axes else grad


def _mm(a, b):
    if a.ndim >= 2 and b.ndim >= 2 and a.shape[:-2] == b.shape[:-2]:
        return native_matmul(a, b)
    return np.matmul(a, b)


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False):
        self.data = np.array(data, dtype=np.float64, copy=True)
        if not self.data.size:
            raise ValueError("expected a nonempty tensor")
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = ()
        self._pullback = None

    @property
    def shape(self):
        return self.data.shape

    @staticmethod
    def _as_tensor(value):
        return value if isinstance(value, Tensor) else Tensor(value)

    @classmethod
    def _result(cls, data, parents, pullback):
        result = cls(data, _recording.get() and any(p.requires_grad for p in parents))
        if result.requires_grad:
            result._parents = parents
            result._pullback = pullback
        return result

    def __matmul__(self, other):
        other = self._as_tensor(other)
        a, b = self.data, other.data
        out = _mm(a, b)

        def backward(g):
            left = a[None, :] if a.ndim == 1 else a
            right = b[:, None] if b.ndim == 1 else b
            # Restore the two matrix axes removed by NumPy's vector convention.
            if b.ndim == 1:
                g = np.expand_dims(g, -1)
            if a.ndim == 1:
                g = np.expand_dims(g, -2)
            da = _unbroadcast(_mm(g, right.swapaxes(-1, -2)), left.shape)
            db = _unbroadcast(_mm(left.swapaxes(-1, -2), g), right.shape)
            return da.reshape(a.shape), db.reshape(b.shape)

        return self._result(out, (self, other), backward)

    def __add__(self, other):
        other = self._as_tensor(other)
        return self._result(self.data + other.data, (self, other),
                            lambda g: (_unbroadcast(g, self.shape), _unbroadcast(g, other.shape)))

    __radd__ = __add__

    def __mul__(self, other):
        other = self._as_tensor(other)
        a, b = self.data, other.data
        return self._result(a * b, (self, other),
                            lambda g: (_unbroadcast(g * b, a.shape), _unbroadcast(g * a, b.shape)))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self._as_tensor(other))

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)):
            raise TypeError("expected a real constant exponent")
        a = self.data
        def backward(g):
            if exponent == 0:
                return (np.zeros_like(a),)
            return (g * exponent * np.power(a, exponent - 1),)
        return self._result(np.power(a, exponent), (self,), backward)

    def __truediv__(self, other):
        return self * self._as_tensor(other) ** -1

    def reshape(self, *shape):
        return self._result(self.data.reshape(*shape), (self,), lambda g: (g.reshape(self.shape),))

    def transpose(self, *axes):
        perm = tuple(reversed(range(self.data.ndim))) if not axes else axes
        out = self.data.transpose(perm)
        inverse = np.argsort([i % self.data.ndim for i in perm])
        return self._result(out, (self,), lambda g: (g.transpose(inverse),))

    def __getitem__(self, index):
        def backward(g):
            grad = np.zeros_like(self.data)
            np.add.at(grad, index, g)
            return (grad,)
        return self._result(self.data[index], (self,), backward)

    def sum(self, axis=None, keepdims=False):
        out = self.data.sum(axis=axis, keepdims=keepdims)
        def backward(g):
            if axis is not None and not keepdims and self.data.ndim:
                g = np.expand_dims(g, axis=axis)
            return (np.broadcast_to(g, self.shape),)
        return self._result(out, (self,), backward)

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis, keepdims)
        return total * (total.data.size / self.data.size)

    def relu(self):
        return self._result(np.maximum(self.data, 0), (self,), lambda g: (g * (self.data > 0),))

    def softmax(self, axis=-1):
        x = self.data
        exp = np.exp(x - x.max(axis=axis, keepdims=True))
        prob = exp / exp.sum(axis=axis, keepdims=True)
        return self._result(prob, (self,), lambda g: (prob * (g - (g * prob).sum(axis, keepdims=True)),))

    def backward(self):
        """Accumulate gradients on trainable leaves of a single-number loss."""
        if self.data.size != 1 or not self.requires_grad:
            raise ValueError("backward needs a scalar loss connected to a trainable tensor")
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen and node.requires_grad:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent in node._parents)
        pending = {self: np.ones_like(self.data)}
        for node in reversed(order):
            grad = pending.pop(node)
            if not node._parents:
                node.grad = grad.copy() if node.grad is None else node.grad + grad
                continue
            for parent, part in zip(node._parents, node._pullback(grad)):
                if parent.requires_grad:
                    pending[parent] = pending[parent] + part if parent in pending else part


def mse(prediction, targets):
    targets = Tensor._as_tensor(targets)
    if targets.shape != prediction.shape:
        raise ValueError("targets and prediction must have matching shapes")
    return ((prediction - targets) ** 2).mean().reshape(1, 1)


def cross_entropy(scores, labels):
    """Mean cross entropy over leading dimensions, with classes on the last axis."""
    labels = np.asarray(labels)
    if scores.data.ndim < 1 or labels.shape != scores.shape[:-1] or labels.dtype.kind not in "ui":
        raise ValueError("supply one integer label per class-score vector")
    classes = scores.shape[-1]
    if np.any(labels < 0) or np.any(labels >= classes):
        raise ValueError("label outside the model's output range")
    x = scores.data.reshape(-1, classes)
    labels = labels.ravel()
    shifted = x - x.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    totals = exp.sum(axis=1, keepdims=True)
    row = np.arange(len(labels))
    loss = (np.log(totals[:, 0]) - shifted[row, labels]).mean()
    slope = exp / totals
    slope[row, labels] -= 1
    slope = slope.reshape(scores.shape) / len(labels)
    return Tensor._result([[loss]], (scores,), lambda g: (g.item() * slope,))
