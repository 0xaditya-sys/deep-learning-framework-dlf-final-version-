"""Parameter updates for CPU training."""
import numpy as np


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


class AdamW(SGD):
    """Adam with bias correction and decoupled weight decay."""
    def __init__(self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(parameters, lr)
        if lr < 0 or eps <= 0 or weight_decay < 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError("invalid AdamW hyperparameters")
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.state = {}

    def step(self):
        for p in self.parameters:
            if p.grad is None:
                continue
            if p not in self.state:
                self.state[p] = (0, np.zeros_like(p.data), np.zeros_like(p.data))
            t, mean, variance = self.state[p]
            t += 1
            mean = self.beta1 * mean + (1 - self.beta1) * p.grad
            variance = self.beta2 * variance + (1 - self.beta2) * p.grad ** 2
            direction = (mean / (1 - self.beta1 ** t)) / (np.sqrt(variance / (1 - self.beta2 ** t)) + self.eps)
            p.data = (1 - self.lr * self.weight_decay) * p.data - self.lr * direction
            self.state[p] = (t, mean, variance)
