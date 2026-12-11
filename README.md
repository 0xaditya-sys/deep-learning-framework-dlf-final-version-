# LittleGrad classroom project

LittleGrad is a small CPU deep learning framework written in Python and C. The example model learns to read a single handwritten digit. The ZIP includes its trained weights, so you can try it immediately after installation.

## Run your first prediction

Extract the ZIP and open a terminal inside the littlegrad-project folder. Use Python 3.10 or newer with a C compiler compatible with your Python installation. On Windows, that usually means the Microsoft C++ Build Tools with the Desktop development with C++ workload. On macOS, install the Xcode Command Line Tools. On Linux, install a C compiler and the development headers for your Python version.

Create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\activate.bat` in Windows Command Prompt. Then run the following two commands.

    python -m pip install -e ".[train]"
    python digits.py predict

The second command reads the included drawing and prints `Predicted digit: 7`. To try your own digit, copy drawing.txt and edit its grid. Each of the eight rows has eight brightness values separated by spaces. Use 0 for the dark background and 16 for the brightest ink. Keep the digit upright and centered. Run `python digits.py predict my_drawing.txt`.

## How the model works

Each 8-by-8 image supplies 64 brightness values. A linear layer combines them into 32 numbers. ReLU keeps positive numbers and turns negative ones into zero. A final linear layer produces ten scores. The position of the largest score is the model's guess, from 0 through 9.

The function digit_model() in digits.py describes this network. The train() function gives it pictures with known answers and adjusts its weights. The predict() function loads saved weights and uses the resulting network to read a picture.

## Train and check

    python digits.py train --weights my_weights.npz
    python digits.py predict drawing.txt --weights my_weights.npz
    python -m unittest -v

Training uses scikit-learn's bundled copy of the UCI Optical Recognition of Handwritten Digits dataset. Scikit-learn supplies the examples and the split. LittleGrad performs the predictions, computes gradients, and updates the weights.

The training script holds out a stratified random 20% of the images before training. It scales brightness by dividing by 16 and trains for 60 passes over the remaining 1,437 images. In the included run, the reloaded model classified 346 of 360 held-out images correctly (96.1%). This score measures performance on similar 8-by-8 digit drawings. The model expects the pixel grid described above.

## Inside the framework

| File | What to look for |
|---|---|
| littlegrad/kernels.c | The C loops multiply two tables of numbers. The same routine runs for forward and backward matrix products. |
| littlegrad/core.py | Tensor remembers each calculation. backward() follows those calculations in reverse. NumPy handles array storage and the other numerical operations. The loss functions score wrong answers. |
| littlegrad/__init__.py | Linear and ReLU build layers. Sequential connects them. SGD updates weights. save() and load() preserve the learned numbers. |
| digits.py | An entire model built with the framework, from labeled examples to predictions. |
| test_framework.py | A check of C matrix multiplication, a gradient check using tiny changes to weights, and a model that learns the line y = 3x + 2. |

This version works with nonempty two-dimensional number arrays and single-number losses. Use the same layer structure when loading saved weights.
