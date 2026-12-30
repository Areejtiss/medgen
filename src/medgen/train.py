"""Training of the five models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np

from .data import XRAY_NORMAL, Dataset
from .metrics import PCA, class_variety, frechet_distance
from .models import reconstruction_loss
from .store import build_model, save_model


@dataclass(frozen=True)
class Run:
    dataset: str
    kind: str
    epochs: int
    batch_size: int
    size: dict


RUNS = {
    "xray-ae": Run("xray", "ae", 60, 64, {"latent_dim": 32}),
    "xray-vae": Run("xray", "vae", 60, 64, {"latent_dim": 32}),
    "blood-ae": Run("blood", "ae", 30, 128, {"latent_dim": 64}),
    "blood-vae": Run("blood", "vae", 30, 128, {"latent_dim": 64}),
    "blood-gan": Run("blood", "gan", 40, 64, {"noise_dim": 100}),
}
KL_WARMUP_SHARE = 0.25
SNAPSHOTS_PER_CLASS = 3


class KLWarmup(keras.callbacks.Callback):
    """Raise beta linearly to 1, so the VAE learns to use its code before it is regularized."""

    def __init__(self, epochs: int):
        super().__init__()
        self.epochs = max(1, epochs)

    def on_epoch_begin(self, epoch, logs=None):
        self.model.beta.assign(min(1.0, (epoch + 1) / self.epochs))


class GANMonitor(keras.callbacks.Callback):
    """After each epoch, score samples against validation data and keep fixed samples.

    GAN losses do not say whether samples improve. The Frechet distance does, but it hides a
    collapse limited to a few classes, so the variety of the worst class is logged as well.
    """

    def __init__(self, data: Dataset, seed: int):
        super().__init__()
        self.pca = PCA(data.train.images)
        self.labels = data.val.labels
        self.real = self.pca.transform(data.val.images)
        self.rng = np.random.default_rng(seed)
        self.snapshots: list[np.ndarray] = []

    def on_train_begin(self, logs=None):
        gan = self.model
        self.fixed_labels = np.repeat(np.arange(gan.num_classes), SNAPSHOTS_PER_CLASS)
        self.fixed_noise = self.rng.standard_normal((len(self.fixed_labels), gan.noise_dim))
        self.eval_noise = self.rng.standard_normal((len(self.labels), gan.noise_dim))

    def on_epoch_end(self, epoch, logs=None):
        fake = self.pca.transform(self.model.generate(self.labels, self.eval_noise))
        logs["val_frechet"] = frechet_distance(self.real, fake)
        logs["val_min_variety"] = class_variety(self.real, self.labels, fake, self.labels).min()
        grid = self.model.generate(self.fixed_labels, self.fixed_noise)
        self.snapshots.append((grid * 255).round().astype("uint8"))


def train(
    name: str,
    data: Dataset,
    out: Path | str = "models",
    epochs: int | None = None,
    batch_size: int | None = None,
    seed: int = 0,
    verbose: int = 2,
):
    """Train one of `RUNS` on `data`, save it under `out`, and return it."""
    run = RUNS[name]
    epochs, batch_size = epochs or run.epochs, batch_size or run.batch_size
    keras.utils.set_random_seed(seed)

    train_split, val_split = data.train, data.val
    if run.dataset == "xray":
        # Anomaly detection: the models must never see a sick lung.
        train_split, val_split = train_split.only(XRAY_NORMAL), val_split.only(XRAY_NORMAL)
    config = {
        "dataset": run.dataset,
        "kind": run.kind,
        "classes": list(data.classes),
        "channels": train_split.images.shape[-1],
        "train_images": len(train_split),
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        **run.size,
    }
    model = build_model(config)
    fit = {"epochs": epochs, "batch_size": batch_size, "verbose": verbose}
    x = train_split.images
    monitor = None
    start = time.perf_counter()
    if run.kind == "gan":
        monitor = GANMonitor(data, seed + 1)
        model.compile()
        result = model.fit(x, train_split.labels, callbacks=[monitor], **fit)
    else:
        steps = epochs * int(np.ceil(len(x) / batch_size))
        schedule = keras.optimizers.schedules.CosineDecay(1e-3, steps, alpha=0.01)
        # The metric is the reconstruction term alone; the VAE's `loss` also has the KL.
        model.compile(
            keras.optimizers.Adam(schedule),
            loss=reconstruction_loss,
            metrics=[keras.metrics.MeanMetricWrapper(reconstruction_loss, name="reconstruction")],
        )
        callbacks = [KLWarmup(round(KL_WARMUP_SHARE * epochs))] if run.kind == "vae" else []
        val = (val_split.images, val_split.images)
        result = model.fit(x, x, validation_data=val, callbacks=callbacks, **fit)
    config["train_seconds"] = round(time.perf_counter() - start)

    history = {k: [round(float(v), 4) for v in values] for k, values in result.history.items()}
    save_model(name, model, config, history, out)
    if monitor is not None:
        np.savez_compressed(Path(out) / f"{name}-snapshots.npz", images=np.stack(monitor.snapshots))
    return model
