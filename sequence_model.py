"""Train a small decoder-only Transformer on tokens or on your own text."""
import argparse
from pathlib import Path
import numpy as np
from littlegrad import (Module, Embedding, TransformerBlock, LayerNorm, Linear,
                        AdamW, cross_entropy, no_grad)


class Decoder(Module):
    def __init__(self, vocabulary, context, rng, width=24, heads=3):
        self.context = context
        self.token = Embedding(vocabulary, width, rng)
        self.position = Embedding(context, width, rng)
        self.block = TransformerBlock(width, heads, 2 * width, causal=True, rng=rng)
        self.norm = LayerNorm(width)
        self.readout = Linear(width, vocabulary, rng)

    def forward(self, ids):
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.context:
            raise ValueError("expected token IDs of shape (batch, length) within the context limit")
        x = self.token(ids) + self.position(np.arange(ids.shape[1]))
        return self.readout(self.norm(self.block(x)))


def repeat_demo():
    # Every input is A B A. Predict B. Entire ordered pairs are held out.
    rng = np.random.default_rng(14)
    pairs = np.array([(a, b) for a in range(12) for b in range(12) if a != b])
    pairs = rng.permutation(pairs)
    train, test = pairs[32:], pairs[:32]
    model = Decoder(12, 3, rng)
    opt = AdamW(model.parameters(), lr=0.003)
    for _ in range(60):
        for batch in np.array_split(rng.permutation(train), 5):
            opt.zero_grad()
            scores = model(batch[:, [0, 1, 0]])[:, -1]
            cross_entropy(scores, batch[:, 1]).backward()
            opt.step()
    with no_grad():
        scores = model.eval()(test[:, [0, 1, 0]])[:, -1]
    print(f"Held-out repeat patterns: {sum(scores.data.argmax(-1) == test[:, 1])}/{len(test)}")


def train_text(path, steps, seed, weights):
    text = Path(path).read_text(encoding="utf-8")
    split = int(len(text) * 0.9)
    context = min(32, len(text) - split - 1, split - 1)
    if context < 2 or steps < 1:
        raise ValueError("supply at least 21 characters and a positive step count")
    alphabet = sorted(set(text))
    mapping = {ch: i for i, ch in enumerate(alphabet)}
    ids = np.array([mapping[ch] for ch in text])
    train, validation = ids[:split], ids[split:]
    rng = np.random.default_rng(seed)
    model = Decoder(len(alphabet), context, rng)
    opt = AdamW(model.parameters(), lr=0.002)
    offsets = np.arange(context)
    for _ in range(steps):
        starts = rng.integers(len(train) - context, size=(16, 1))
        idx = starts + offsets
        opt.zero_grad()
        cross_entropy(model(train[idx]), train[idx + 1]).backward()
        opt.step()
    model.eval()
    with no_grad():
        starts = np.linspace(0, len(validation)-context-1, num=min(32, len(validation)-context), dtype=int)
        idx = starts[:, None] + offsets
        loss = cross_entropy(model(validation[idx]), validation[idx+1])
        print(f"Held-out next-character loss: {loss.data.item():.3f}")
        sample = list(train[:context])
        for _ in range(100):
            logits = model(np.array([sample[-context:]]))[:, -1]
            sample.append(rng.choice(len(alphabet), p=logits.softmax().data[0]))
        print("Sample:", "".join(alphabet[i] for i in sample))
    if weights:
        model.save(weights)
        print("Reload with the same sorted alphabet and context length", context)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="UTF-8 training corpus; omit for the repeat-pattern demo")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--weights", help="save weights when training on a text file")
    args = parser.parse_args()
    if args.text:
        train_text(args.text, args.steps, args.seed, args.weights)
    else:
        repeat_demo()
