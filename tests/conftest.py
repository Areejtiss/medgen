import medgen  # noqa: F401, I001  (selects the Keras backend before anything imports keras)

import numpy as np
import pytest

from medgen.data import Dataset, Split


def _bars(n: int, channels: int, seed: int) -> Split:
    """Class 0 is a horizontal bar, class 1 a vertical one."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 2
    images = np.zeros((n, 28, 28, channels), dtype="float32")
    for image, label, position in zip(images, labels, rng.integers(4, 22, n), strict=True):
        if label:
            image[:, position : position + 3] = 0.9
        else:
            image[position : position + 3] = 0.9
    return Split(images, labels)


def _dataset(channels: int, classes: tuple[str, str]) -> Dataset:
    return Dataset(_bars(256, channels, 0), _bars(80, channels, 1), _bars(80, channels, 2), classes)


@pytest.fixture(scope="session")
def xray() -> Dataset:
    return _dataset(1, ("normal", "pneumonia"))


@pytest.fixture(scope="session")
def blood() -> Dataset:
    return _dataset(3, ("basophil", "eosinophil"))
