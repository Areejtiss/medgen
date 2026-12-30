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
    class_variety,
    frechet_distance,
    knn_predict,
    precision_recall,
    sharpness,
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


def evaluate_blood(data: Dataset, models: Path | str = "models", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ae, vae, gan = (load_model(f"blood-{kind}", models) for kind in ("ae", "vae", "gan"))
    train, test = data.train, data.test
    n = len(test)
    pca = PCA(train.images)
    train_features, real = pca.transform(train.images), pca.transform(test.images)
    real_sharpness = sharpness(test.images)

    def quality(images):
        fake = pca.transform(images)
        precision, recall = precision_recall(real, fake)
        return {
            "frechet": round(frechet_distance(real, fake), 2),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "sharpness_vs_real": round(sharpness(images) / real_sharpness, 3),
        }

    # An autoencoder has no prior; a Gaussian fitted to its training codes is the simplest
    # fair way to sample from it.
    codes = ae.encode(train.images)
    fitted = rng.multivariate_normal(codes.mean(0), np.cov(codes, rowvar=False), size=n)
    prior = rng.standard_normal((n, vae.latent_dim))
    gan_images = gan.generate(test.labels, rng.standard_normal((n, gan.noise_dim)))
    reference = train.images[rng.choice(len(train), min(n, len(train)), replace=False)]

    def agreement(features):
        hits = knn_predict(train_features, train.labels, features) == test.labels
        by_class = {
            c: round(float(hits[test.labels == i].mean()), 3) for i, c in enumerate(data.classes)
        }
        return {"overall": round(float(hits.mean()), 3), "per_class": by_class}

    gan_features = pca.transform(gan_images)
    variety = class_variety(real, test.labels, gan_features, test.labels)
    return {
        "test_images": n,
        "samples": {
            "real_train_images": quality(reference),
            "gan": quality(gan_images),
            "vae_prior": quality(vae.decode(prior)),
            "ae_fitted_gaussian": quality(ae.decode(fitted)),
        },
        # Is the nearest real training cell of the requested type? Real test cells set the
        # ceiling, because nearest neighbours are far from perfect on them too.
        "label_agreement_knn": {
            "real_test_images": agreement(real),
            "gan": agreement(gan_features),
        },
        "gan_class_variety": {
            c: round(float(v), 3) for c, v in zip(data.classes, variety, strict=True)
        },
    }


def write_metrics(metrics: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
