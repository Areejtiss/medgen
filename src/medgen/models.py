"""The networks: convolutional autoencoder, VAE and conditional DCGAN, all for 28x28 images."""

from __future__ import annotations

import keras
import numpy as np
import torch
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


def build_generator(noise_dim: int, num_classes: int, channels: int) -> keras.Model:
    """(noise, label) -> image in [-1, 1]."""
    noise = keras.Input((noise_dim,), name="noise")
    label = keras.Input((), dtype="int32", name="label")
    x = layers.Concatenate()([noise, layers.Embedding(num_classes, 50)(label)])
    x = layers.Dense(7 * 7 * 128, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Reshape((7, 7, 128))(x)
    x = layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2DTranspose(channels, 4, strides=2, padding="same", activation="tanh")(x)
    return keras.Model([noise, label], x, name="generator")


def build_discriminator(num_classes: int, channels: int) -> keras.Model:
    """(image, label) -> real/fake logit. The label enters as an extra learned image channel."""
    image = keras.Input((SIZE, SIZE, channels), name="image")
    label = keras.Input((), dtype="int32", name="label")
    label_map = layers.Embedding(num_classes, SIZE * SIZE)(label)
    x = layers.Concatenate()([image, layers.Reshape((SIZE, SIZE, 1))(label_map)])
    x = layers.Conv2D(64, 4, strides=2, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Conv2D(128, 4, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Flatten()(x)
    return keras.Model([image, label], layers.Dense(1)(x), name="discriminator")


class ConditionalDCGAN(keras.Model):
    """DCGAN whose generator and discriminator both see the class.

    Samples come from `ema_generator`, a running average of the generator's weights: the raw
    generator keeps oscillating against the discriminator, the average is much steadier.
    """

    def __init__(
        self,
        num_classes: int,
        noise_dim: int,
        channels: int,
        ema_decay: float = 0.999,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.noise_dim = noise_dim
        self.ema_decay = ema_decay
        self.generator = build_generator(noise_dim, num_classes, channels)
        self.discriminator = build_discriminator(num_classes, channels)
        self.ema_generator = build_generator(noise_dim, num_classes, channels)
        self.ema_generator.set_weights(self.generator.get_weights())
        self.ema_generator.trainable = False
        self.steps = 0
        self.d_loss = keras.metrics.Mean(name="d_loss")
        self.g_loss = keras.metrics.Mean(name="g_loss")
        # All parts are built above; without this, `fit` would try to build by calling the model.
        self.built = True

    def compile(
        self,
        learning_rate: float = 2e-4,
        label_smoothing: float = 0.1,
        mode_seeking: float = 1.0,
    ):
        super().compile()
        self.d_optimizer = keras.optimizers.Adam(learning_rate, beta_1=0.5)
        self.g_optimizer = keras.optimizers.Adam(learning_rate, beta_1=0.5)
        self.label_smoothing = label_smoothing
        self.mode_seeking = mode_seeking

    @staticmethod
    def _random_flips(images):
        """Mirror images at random: a cell under a microscope has no fixed orientation."""
        for axis in (1, 2):
            mask = torch.rand(len(images), 1, 1, 1, device=images.device) < 0.5
            images = torch.where(mask, images.flip(axis), images)
        return images

    @staticmethod
    def _bce(logits, target: float):
        return ops.mean(
            keras.losses.binary_crossentropy(
                ops.full_like(logits, target), logits, from_logits=True
            )
        )

    @staticmethod
    def _apply(loss, network, optimizer):
        # Unlike `backward`, this skips gradients of the other network, which are not needed.
        gradients = torch.autograd.grad(loss, [w.value for w in network.trainable_weights])
        with torch.no_grad():
            optimizer.apply(gradients, network.trainable_weights)

    def _update_ema(self):
        self.steps += 1
        # A smaller decay early on lets the average forget the random initialization.
        decay = min(self.ema_decay, (1 + self.steps) / (10 + self.steps))
        with torch.no_grad():
            for average, current in zip(
                self.ema_generator.weights, self.generator.weights, strict=True
            ):
                average.value.lerp_(current.value, 1 - decay)

    def train_step(self, data):
        images, labels = data
        images = self._random_flips(2.0 * images - 1.0)
        labels = ops.reshape(labels, (-1,))
        batch = ops.shape(images)[0]

        noise = keras.random.normal((batch, self.noise_dim))
        fakes = self.generator([noise, labels], training=True)

        # Discriminator: real images towards 1 (smoothed), generated ones towards 0.
        real_logits = self.discriminator([images, labels], training=True)
        fake_logits = self.discriminator([fakes.detach(), labels], training=True)
        d_loss = 0.5 * (
            self._bce(real_logits, 1.0 - self.label_smoothing) + self._bce(fake_logits, 0.0)
        )
        self._apply(d_loss, self.discriminator, self.d_optimizer)

        # Generator: non-saturating loss, i.e. make the discriminator answer "real".
        g_loss = self._bce(self.discriminator([fakes, labels], training=True), 1.0)
        # Mode-seeking term (Mao et al., 2019): two noise vectors with the same label must give
        # different images. Without it, some classes collapse to a single picture.
        other_noise = keras.random.normal((batch, self.noise_dim))
        others = self.generator([other_noise, labels], training=True)
        spread = ops.mean(ops.abs(fakes - others)) / ops.mean(ops.abs(noise - other_noise))
        total = g_loss + self.mode_seeking / (spread + 1e-5)
        self._apply(total, self.generator, self.g_optimizer)
        self._update_ema()

        self.d_loss.update_state(d_loss.detach())
        self.g_loss.update_state(g_loss.detach())
        return {"d_loss": self.d_loss.result(), "g_loss": self.g_loss.result()}

    def generate(self, labels: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Return images in [0, 1], one per label."""
        images = self.ema_generator.predict(
            [noise.astype("float32"), np.asarray(labels, dtype="int32")], batch_size=512, verbose=0
        )
        return (images + 1.0) / 2.0
