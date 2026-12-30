"""Generative models for small medical images (Keras 3 on PyTorch)."""

import os

# Keras reads its backend once, at import time, so this must run before `import keras`.
# The GAN has a PyTorch training step and cannot run on another backend.
os.environ["KERAS_BACKEND"] = "torch"

import keras

if keras.backend.backend() != "torch":
    raise ImportError(
        "medgen needs the PyTorch backend, but Keras was already imported with "
        f"'{keras.backend.backend()}'. Import medgen first or set KERAS_BACKEND=torch."
    )

__version__ = "0.1.0"
