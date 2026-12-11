"""Multi-head attention and a pre-normalized Transformer block."""
import numpy as np
from .nn import Module, Linear, Sequential, ReLU, Dropout, LayerNorm


class MultiHeadAttention(Module):
    def __init__(self, width, heads, causal=False, rng=None):
        if min(width, heads) <= 0 or width % heads:
            raise ValueError("width must be a positive multiple of heads")
        self.heads, self.head_width = heads, width // heads
        self.causal = causal
        self.query, self.key, self.value, self.output = (Linear(width, width, rng) for _ in range(4))

    def forward(self, x):
        batch, length, width = x.shape
        def split(layer):
            return layer(x).reshape(batch, length, self.heads, self.head_width).transpose(0, 2, 1, 3)
        q, k, v = split(self.query), split(self.key), split(self.value)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.head_width ** -0.5
        if self.causal:
            scores = scores + np.triu(np.full((length, length), -np.inf), k=1)
        context = scores.softmax(-1) @ v
        return self.output(context.transpose(0, 2, 1, 3).reshape(batch, length, width))


class TransformerBlock(Module):
    def __init__(self, width, heads, hidden, causal=False, dropout=0.0, rng=None):
        self.norm1, self.norm2 = LayerNorm(width), LayerNorm(width)
        self.attention = MultiHeadAttention(width, heads, causal, rng)
        self.ff = Sequential(Linear(width, hidden, rng), ReLU(), Linear(hidden, width, rng))
        self.dropout = Dropout(dropout, rng)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))
        return x + self.dropout(self.ff(self.norm2(x)))
