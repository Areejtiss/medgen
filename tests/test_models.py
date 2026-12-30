import numpy as np
import pytest

from medgen.models import Autoencoder


@pytest.mark.parametrize("network", [Autoencoder])
@pytest.mark.parametrize("channels", [1, 3])
def test_encode_decode_shapes(network, channels):
    model = network(5, channels)
    model(np.zeros((1, 28, 28, channels), "float32"))
    codes = model.encode(np.zeros((3, 28, 28, channels), "float32"))
    images = model.decode(codes)
    assert codes.shape == (3, 5)
    assert images.shape == (3, 28, 28, channels)
    assert images.min() >= 0 and images.max() <= 1
