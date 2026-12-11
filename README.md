# LittleGrad

Build image and sequence models in Python using a CPU deep learning framework with a native C matrix engine. Define a model by connecting layers or subclassing `Module`. The framework discovers trainable weights, records the operations that use them, and calculates gradients for your optimizer.

## Build a model

This classifier accepts batches of 8×8 grayscale drawings. Its convolution learns local patterns, pooling reduces the image size, and its last layer gives each of the ten digits a score.

```python
from littlegrad import (Tensor, Sequential, Conv2d, ReLU, MaxPool2d,
                        Flatten, Linear, AdamW, cross_entropy, no_grad)

model = Sequential(
    Conv2d(1, 8, kernel_size=3, padding=1), ReLU(),
    MaxPool2d(2), Flatten(), Linear(8 * 4 * 4, 10),
)
optimizer = AdamW(model.parameters(), lr=0.003)

# images has shape (batch, 1, 8, 8); labels contains one integer per image.
def train_batch(images, labels):
    model.train()
    optimizer.zero_grad()
    loss = cross_entropy(model(Tensor(images)), labels)
    loss.backward()
    optimizer.step()
    return loss.data.item()

def predict(images):
    model.eval()
    with no_grad():
        return model(Tensor(images)).data.argmax(axis=-1)
```

## Install and run

Use Python 3.10 or later and a compatible C compiler. On Windows install the Microsoft C++ Build Tools with the Desktop development with C++ workload. On macOS use the Xcode Command Line Tools. On Linux use a C compiler and Python development headers.

From the repository root, run `python -m venv .venv`. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\activate.bat` in Windows Command Prompt. Then run:

```sh
python -m pip install -e ".[train]"
python -m unittest -v
```

| Command | What it does |
|---|---|
| `python digits.py predict` | Runs the original saved dense model on drawing.txt. Pass another 8×8 text grid to read your own digit. Use brightness from 0 to 16. |
| `python cnn_digits.py --weights cnn.npz` | Trains a two-convolution image classifier and evaluates it on 360 held-out handwritten digits. |
| `python sequence_model.py` | Trains a causal Transformer to predict the next token in A B A B patterns. The test contains ordered pairs held out from training. |
| `python sequence_model.py --text corpus.txt --steps 500 --weights decoder.npz` | Trains a character-level decoder on the first 90% of a UTF-8 file, evaluates next-character loss on windows from the remaining 10%, and samples 100 characters. |
| `python digits.py train --weights dense.npz` | Retrains the original dense classifier using SGD. |

## Choose your building blocks

| Area | Available API |
|---|---|
| Tensors and gradients | Arbitrary-rank nonempty float64 tensors, broadcasting, matrix products, arithmetic, reductions, reshaping, transposes, indexing, softmax and reverse-mode differentiation. |
| Images | Conv2d with square kernels, stride and zero padding. MaxPool2d supports overlapping windows. Inputs use batch, channel, height, width order. |
| Sequences | Embedding, learned positions in the decoder example, multi-head self-attention with optional causal masking, residual connections, LayerNorm and feed-forward Transformer blocks. The causal mask hides future tokens at each position. |
| Model construction | Sequential, Linear, ReLU, Flatten, Dropout and custom Module subclasses. Assign trainable tensors and layers to module attributes, lists, tuples or dictionaries. |
| Training | SGD, AdamW, mean squared error and cross entropy. Call zero_grad before a new update. Leaf gradients accumulate across backward calls. |
| Inference and weights | eval() disables dropout and no_grad() disables gradient recording. Save or load weights with model.save(path) and model.load(path). Recreate the same architecture and parameter order before loading. |

## What has been verified

The two-convolution classifier trained on 1,437 images from scikit-learn's bundled handwritten digits dataset and recognized 352 of 360 held-out images (97.8%). The Transformer predicted the correct next token for 32 of 32 held-out pairs on the repeat-pattern task. That score measures one simple rule. Text quality depends on the corpus, model size and training time.

The tests compare gradients with numerical estimates, check that changing a future token cannot affect earlier outputs, compare native batched matrix products with NumPy, and exercise shared parameters, overlapping pooling, checkpoint loading and optimizer updates.

## Implementation scope

LittleGrad runs on one CPU process using float64. The C extension handles dense matrix multiplication and matching batches of matrices, including the main convolution and attention products. NumPy handles storage, broadcasting and additional operations. Image patches are materialized in memory. Training costs grow with image size and sequence length, especially because attention constructs a full table of token-to-token scores.

Use this project for learning, prototyping and training small models. GPU execution, mixed precision and distributed training are outside this release. Weight files contain model parameters. Reproducing a text model also requires its vocabulary (the sorted unique characters of the same corpus) and context length printed at save time. Optimizer and random-number states are separate from model weights.
