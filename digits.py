"""Train the digit model, or use its saved weights to read a drawing."""
import argparse
from pathlib import Path
import numpy as np
from littlegrad import Linear, ReLU, Sequential, SGD, Tensor, cross_entropy

ROOT = Path(__file__).resolve().parent


def digit_model():
    rng = np.random.default_rng(42)
    return Sequential(Linear(64, 32, rng), ReLU(), Linear(32, 10, rng))


def train(path):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    x, y = load_digits(return_X_y=True)
    # The dataset stores brightness from 0 to 16. Use the same scale for prediction.
    train_x, test_x, train_y, test_y = train_test_split(
        x / 16, y, test_size=0.2, stratify=y, random_state=42
    )
    model = digit_model()
    optimizer = SGD(model.parameters(), lr=0.1)
    rng = np.random.default_rng(123)
    for epoch in range(60):
        order = rng.permutation(len(train_x))
        total_loss = 0.0
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            optimizer.zero_grad()
            scores = model(Tensor(train_x[batch]))
            loss = cross_entropy(scores, train_y[batch])
            total_loss += loss.data.item() * len(batch)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: training loss {total_loss / len(order):.4f}")
    model.save(path)
    restored = digit_model()
    restored.load(path)
    scores = restored(Tensor(test_x)).data
    correct = int((scores.argmax(axis=1) == test_y).sum())
    print(f"Training drawings: {len(train_y)}")
    print(f"Held-out drawings correct: {correct}/{len(test_y)} ({correct / len(test_y):.1%})")


def predict(path, drawing):
    pixels = np.loadtxt(drawing)
    if pixels.shape != (8, 8) or not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 16)):
        raise ValueError("expected 8 rows of 8 brightness values from 0 to 16")
    model = digit_model()
    model.load(path)
    scores = model(Tensor(pixels.reshape(1, 64) / 16))
    print(f"Predicted digit: {scores.data.argmax()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--weights", type=Path, default=ROOT / "digits_weights.npz")
    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("drawing", nargs="?", type=Path, default=ROOT / "drawing.txt")
    predict_parser.add_argument("--weights", type=Path, default=ROOT / "digits_weights.npz")
    args = parser.parse_args()
    if args.command == "train":
        train(args.weights)
    else:
        predict(args.weights, args.drawing)
