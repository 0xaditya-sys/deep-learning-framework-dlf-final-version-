"""Reverse-mode differentiation for two-dimensional CPU tensors."""
import numpy as np
from ._kernels import matmul


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.array(data, dtype=np.float64, copy=True)
        if self.data.ndim != 2 or self.data.size == 0:
            raise ValueError("expected a nonempty matrix (rows, columns)")
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = ()
        self._pullback = None

    @classmethod
    def _result(cls, data, parents, pullback):
        result = cls(data, any(p.requires_grad for p in parents))
        if result.requires_grad:
            result._parents = parents
            result._pullback = pullback
        return result

    def __matmul__(self, other):
        a, b = self.data, other.data
        return self._result(matmul(a, b), (self, other),
                            lambda g: (matmul(g, b.T), matmul(a.T, g)))

    def __add__(self, other):
        a, b = self.data, other.data
        def reduce_to(grad, shape):
            axes = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
            return grad.sum(axis=axes, keepdims=True) if axes else grad
        return self._result(a + b, (self, other),
                            lambda g: (reduce_to(g, a.shape), reduce_to(g, b.shape)))

    def relu(self):
        mask = self.data > 0
        return self._result(np.maximum(self.data, 0), (self,), lambda g: (g * mask,))

    def backward(self):
        """Accumulate gradients on trainable leaves of a single-number loss."""
        if self.data.size != 1 or not self.requires_grad:
            raise ValueError("backward needs a scalar loss connected to a trainable tensor")
        order, seen = [], set()

        def visit(node):
            if node in seen or not node.requires_grad:
                return
            seen.add(node)
            for parent in node._parents:
                visit(parent)
            order.append(node)

        visit(self)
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
    targets = np.asarray(targets, dtype=np.float64)
    if targets.shape != prediction.data.shape:
        raise ValueError("targets and prediction must have matching shapes")
    error = prediction.data - targets
    return Tensor._result([[np.mean(error ** 2)]], (prediction,),
                          lambda g: (g * 2 * error / error.size,))


def cross_entropy(scores, labels):
    """Mean negative log-probability of the correct class, computed stably."""
    labels = np.asarray(labels)
    rows, classes = scores.data.shape
    if labels.shape != (rows,) or labels.dtype.kind not in "ui":
        raise ValueError("supply one integer label per row")
    if np.any(labels < 0) or np.any(labels >= classes):
        raise ValueError("label outside the model's output range")
    shifted = scores.data - scores.data.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    totals = exp.sum(axis=1, keepdims=True)
    row = np.arange(rows)
    loss = (np.log(totals[:, 0]) - shifted[row, labels]).mean()
    slope = exp / totals
    slope[row, labels] -= 1
    return Tensor._result([[loss]], (scores,), lambda g: (g * slope / rows,))
