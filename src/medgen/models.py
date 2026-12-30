"""The networks: convolutional autoencoder for 28x28 images."""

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
