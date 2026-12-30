"""Score the models on the official test splits."""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np

from .data import XRAY_NORMAL, Dataset
from .metrics import (
    PCA,
    auroc,
    bootstrap_auroc,
)
from .models import PIXEL_STD
from .store import load_model

ALARM_QUANTILE = 0.95  # flag an X-ray if it scores above 95% of healthy validation images


def reconstruction_error(model, images: np.ndarray) -> np.ndarray:
    """Per-image squared error, in the same nats as the training loss."""
    residual = images - model.decode(model.encode(images))
    return (residual**2).sum(axis=(1, 2, 3)) / (2 * PIXEL_STD**2)


def unexplained_variance(rebuilt: np.ndarray, images: np.ndarray) -> np.ndarray:
    """Squared error as a share of each image's own variance (1 - R^2).

    Pneumonia makes lungs hazy, and hazy, low-contrast images are easy to rebuild. The raw
    error rewards them for that; dividing by the variance removes the discount.
    """
    error = ((images - rebuilt) ** 2).mean(axis=(1, 2, 3))
    return error / (images.var(axis=(1, 2, 3)) + 1e-6)


def negative_elbo(vae, images: np.ndarray) -> np.ndarray:
    """Reconstruction error at the posterior mean, plus the KL term."""
    mean, log_var = (keras.ops.convert_to_numpy(t) for t in vae.posterior(images, training=False))
    kl = 0.5 * (mean**2 + np.exp(log_var) - log_var - 1).sum(axis=1)
    return reconstruction_error(vae, images) + kl


def anomaly_scorers(data: Dataset, models: Path | str) -> dict:
    """Every method maps images to scores; higher means less like a healthy X-ray.

    The first two are baselines without deep learning. `*_error` and `vae_elbo` are the textbook
    scores; `ae` and `vae` use the unexplained variance, which was chosen on validation data.
    """
    ae, vae = load_model("xray-ae", models), load_model("xray-vae", models)
    healthy = data.train.only(XRAY_NORMAL).images
    pca = PCA(healthy, components=ae.latent_dim)
    return {
        "low_contrast": lambda x: -x.std(axis=(1, 2, 3)),
        "pca": lambda x: unexplained_variance(pca.reconstruct(x), x),
        "ae_error": lambda x: reconstruction_error(ae, x),
        "vae_elbo": lambda x: negative_elbo(vae, x),
        "ae": lambda x: unexplained_variance(ae.decode(ae.encode(x)), x),
        "vae": lambda x: unexplained_variance(vae.decode(vae.encode(x)), x),
    }


def evaluate_xray(data: Dataset, models: Path | str = "models") -> dict:
    sick = data.test.labels != XRAY_NORMAL
    healthy_val = data.val.only(XRAY_NORMAL).images
    methods = {}
    for name, score in anomaly_scorers(data, models).items():
        scores = score(data.test.images)
        alarm = scores > np.quantile(score(healthy_val), ALARM_QUANTILE)
        low, high = bootstrap_auroc(scores, sick)
        methods[name] = {
            "auroc": round(auroc(scores, sick), 3),
            "auroc_95ci": [round(low, 3), round(high, 3)],
            "sensitivity": round(float(alarm[sick].mean()), 3),
            "specificity": round(float(1 - alarm[~sick].mean()), 3),
        }
    return {
        "test_images": {"normal": int((~sick).sum()), "pneumonia": int(sick.sum())},
        "methods": methods,
    }


def write_metrics(metrics: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
