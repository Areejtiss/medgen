import keras
import numpy as np
import pytest

from medgen.models import VAE, Autoencoder, reconstruction_loss


@pytest.mark.parametrize("network", [Autoencoder, VAE])
@pytest.mark.parametrize("channels", [1, 3])
def test_encode_decode_shapes(network, channels):
    model = network(5, channels)
    model(np.zeros((1, 28, 28, channels), "float32"))
    codes = model.encode(np.zeros((3, 28, 28, channels), "float32"))
    images = model.decode(codes)
    assert codes.shape == (3, 5)
    assert images.shape == (3, 28, 28, channels)
    assert images.min() >= 0 and images.max() <= 1


def test_vae_loss_is_reconstruction_plus_beta_times_kl(xray):
    vae = VAE(4, 1)
    vae.compile(
        loss=reconstruction_loss,
        metrics=[keras.metrics.MeanMetricWrapper(reconstruction_loss, name="reconstruction")],
    )
    x = xray.val.images
    vae(x[:1])
    for beta in (0.0, 0.5, 1.0):
        vae.beta.assign(beta)
        logs = vae.evaluate(x, x, batch_size=len(x), verbose=0, return_dict=True)
        assert logs["kl"] > 0
        assert logs["loss"] == pytest.approx(logs["reconstruction"] + beta * logs["kl"], rel=1e-4)


def test_vae_kl_matches_closed_form():
    vae = VAE(3, 1)
    x = np.zeros((2, 28, 28, 1), "float32")
    vae(x)
    # Zero the last encoder layer's kernel, so its bias is exactly (mean, log-variance).
    mean, log_var = np.array([1.0, 0.0, -2.0]), np.array([0.0, 1.0, -1.0])
    last = vae.encoder.layers[-1]
    last.set_weights([np.zeros(last.kernel.shape), np.concatenate([mean, log_var])])
    vae.kl_tracker.reset_state()
    vae(x)
    expected = 0.5 * np.sum(mean**2 + np.exp(log_var) - log_var - 1)
    assert float(vae.kl_tracker.result()) == pytest.approx(expected, rel=1e-5)
