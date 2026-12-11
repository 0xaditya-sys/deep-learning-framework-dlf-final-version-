"""Train a convolutional classifier on 8-by-8 handwritten digit images."""
import argparse
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from littlegrad import (Sequential, Conv2d, MaxPool2d, ReLU, Flatten, Linear,
                        Tensor, AdamW, cross_entropy, no_grad)


def classifier(rng):
    return Sequential(
        Conv2d(1, 8, 3, padding=1, rng=rng), ReLU(), MaxPool2d(2),
        Conv2d(8, 16, 3, padding=1, rng=rng), ReLU(), MaxPool2d(2),
        Flatten(), Linear(16 * 2 * 2, 10, rng),
    )


def train(epochs, weights):
    digits = load_digits()
    x, test_x, y, test_y = train_test_split(
        digits.images[:, None] / 16, digits.target, test_size=0.2,
        random_state=42, stratify=digits.target,
    )
    rng = np.random.default_rng(27)
    model = classifier(rng)
    opt = AdamW(model.parameters(), lr=0.004)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 32):
            batch = order[start:start + 32]
            opt.zero_grad()
            cross_entropy(model(Tensor(x[batch])), y[batch]).backward()
            opt.step()
    model.eval()
    with no_grad():
        pred = model(Tensor(test_x)).data.argmax(-1)
    correct = int((pred == test_y).sum())
    print(f"Held-out digits: {correct}/{len(test_y)} ({correct/len(test_y):.1%})")
    if weights:
        model.save(weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--weights", help="optional output .npz file")
    args = parser.parse_args()
    train(args.epochs, args.weights)
