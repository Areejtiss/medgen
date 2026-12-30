import keras
import numpy as np
import pytest
import torch

from medgen.evaluate import negative_elbo, unexplained_variance
from medgen.models import VAE, ConditionalDCGAN, reconstruction_loss
from medgen.store import build_model


@pytest.mark.parametrize("kind", ["ae", "vae"])
@pytest.mark.parametrize("channels", [1, 3])
def test_encode_decode_shapes(kind, channels):
    model = build_model({"kind": kind, "latent_dim": 5, "channels": channels})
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
    # The anomaly score must add the same KL.
    rebuilt = vae.decode(vae.encode(x))
    error = keras.ops.convert_to_numpy(reconstruction_loss(x, rebuilt))
    np.testing.assert_allclose(negative_elbo(vae, x), error + expected, rtol=1e-4)


def test_gan_step_updates_both_networks_and_the_average(blood):
    gan = ConditionalDCGAN(2, 8, 3)
    gan.compile()
    networks = (gan.generator, gan.discriminator, gan.ema_generator)
    before = [[w.copy() for w in n.get_weights()] for n in networks]
    logs = gan.fit(blood.train.images, blood.train.labels, batch_size=64, verbose=0)
    for old, network in zip(before, networks, strict=True):
        assert all(
            not np.array_equal(a, b) for a, b in zip(old, network.get_weights(), strict=True)
        )
    assert np.isfinite([logs.history["d_loss"][0], logs.history["g_loss"][0]]).all()


def test_gan_generation_depends_on_label_and_is_deterministic():
    gan = ConditionalDCGAN(2, 8, 3)
    noise = np.random.default_rng(0).standard_normal((4, 8))
    zeros = gan.generate(np.zeros(4), noise)
    assert zeros.shape == (4, 28, 28, 3)
    assert zeros.min() >= 0 and zeros.max() <= 1
    np.testing.assert_array_equal(zeros, gan.generate(np.zeros(4), noise))
    assert not np.allclose(zeros, gan.generate(np.ones(4), noise))


def test_random_flips_only_mirror_images():
    images = torch.rand(32, 28, 28, 3)
    flipped = ConditionalDCGAN._random_flips(images)
    options = [images, images.flip(1), images.flip(2), images.flip(1, 2)]
    matches = torch.stack([(flipped == o).flatten(1).all(1) for o in options])
    assert matches.any(0).all()
    assert matches.any(1).sum() > 1


def test_unexplained_variance_ignores_contrast():
    rng = np.random.default_rng(0)
    images, rebuilt = rng.random((2, 5, 28, 28, 1))
    score = unexplained_variance(rebuilt, images)
    np.testing.assert_allclose(score, unexplained_variance(rebuilt / 4, images / 4), rtol=1e-3)
    np.testing.assert_allclose(unexplained_variance(images, images), 0)
