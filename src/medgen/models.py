"""The networks: convolutional autoencoder and VAE for 28x28 images."""

from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

SIZE = 28
PIXEL_STD = 0.1  # assumed noise of the Gaussian likelihood; sets the reconstruction/KL balance


def reconstruction_loss(y_true, y_pred):
    """Gaussian negative log-likelihood per image, in nats, without its constant term.

    Summing over pixels (not averaging) keeps it on the scale of the KL term, so the VAE loss
    with beta=1 is the usual negative ELBO.
    """
    return ops.sum(ops.square(y_true - y_pred), axis=(1, 2, 3)) / (2 * PIXEL_STD**2)


def build_encoder(outputs: int, channels: int) -> keras.Model:
    """Image -> `outputs` numbers, downsampling with strided convolutions."""
    return keras.Sequential(
        [
            keras.Input((SIZE, SIZE, channels)),
            layers.Conv2D(32, 4, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.Conv2D(64, 4, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dense(outputs),
        ],
        name="encoder",
    )


def build_decoder(latent_dim: int, channels: int) -> keras.Model:
    """Latent code -> image in [0, 1], upsampling with transposed convolutions."""
    return keras.Sequential(
        [
            keras.Input((latent_dim,)),
            layers.Dense(256, activation="relu"),
            layers.Dense(7 * 7 * 64, use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.Reshape((7, 7, 64)),
            layers.Conv2DTranspose(32, 4, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.Conv2DTranspose(channels, 4, strides=2, padding="same", activation="sigmoid"),
        ],
        name="decoder",
    )


class Autoencoder(keras.Model):
    """Deterministic compression: image -> code -> image."""

    def __init__(self, latent_dim: int, channels: int, **kwargs):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.encoder = build_encoder(latent_dim, channels)
        self.decoder = build_decoder(latent_dim, channels)

    def call(self, x, training=None):
        return self.decoder(self.encoder(x, training=training), training=training)

    def encode(self, images: np.ndarray) -> np.ndarray:
        return self.encoder.predict(images, batch_size=512, verbose=0)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return self.decoder.predict(codes, batch_size=512, verbose=0)


class VAE(keras.Model):
    """Variational autoencoder with a diagonal Gaussian posterior and an N(0, I) prior.

    Same encoder/decoder layout as `Autoencoder`, so differences come from the objective.
    `beta` weights the KL term; it is a variable so that training can warm it up.
    """

    def __init__(self, latent_dim: int, channels: int, **kwargs):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.encoder = build_encoder(2 * latent_dim, channels)
        self.decoder = build_decoder(latent_dim, channels)
        self.noise = keras.random.SeedGenerator()
        self.beta = self.add_weight(name="beta", initializer="ones", trainable=False)
        self.kl_tracker = keras.metrics.Mean(name="kl")

    def posterior(self, x, training=None):
        """Return the mean and log-variance of q(z | x)."""
        mean, log_var = ops.split(self.encoder(x, training=training), 2, axis=-1)
        return mean, ops.clip(log_var, -10.0, 10.0)

    def call(self, x, training=None):
        mean, log_var = self.posterior(x, training=training)
        # Reparameterization: the randomness is an input, so gradients reach mean and log_var.
        epsilon = keras.random.normal(ops.shape(mean), seed=self.noise)
        z = mean + ops.exp(0.5 * log_var) * epsilon
        kl = 0.5 * ops.sum(ops.square(mean) + ops.exp(log_var) - log_var - 1.0, axis=-1)
        self.add_loss(self.beta * ops.mean(kl))
        self.kl_tracker.update_state(ops.stop_gradient(kl))
        return self.decoder(z, training=training)

    def encode(self, images: np.ndarray) -> np.ndarray:
        """Return posterior means."""
        return self.encoder.predict(images, batch_size=512, verbose=0)[:, : self.latent_dim]

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return self.decoder.predict(codes, batch_size=512, verbose=0)
