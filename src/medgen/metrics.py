"""Metrics for generated images and for anomaly scores (NumPy only)."""

from __future__ import annotations

import numpy as np


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two feature sets (the FID formula)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root_a = _sqrtm_psd(cov_a)
    # Tr((A B)^1/2) equals Tr((A^1/2 B A^1/2)^1/2), whose argument is symmetric.
    cross = np.linalg.eigvalsh(root_a @ cov_b @ root_a)
    trace_root = np.sqrt(np.clip(cross, 0.0, None)).sum()
    mean_term = np.sum((a.mean(0) - b.mean(0)) ** 2)
    return float(max(0.0, mean_term + np.trace(cov_a) + np.trace(cov_b) - 2.0 * trace_root))


def _squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    distances = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2.0 * a @ b.T
    return np.clip(distances, 0.0, None)


def _coverage(points: np.ndarray, reference: np.ndarray, k: int, chunk: int = 1000) -> float:
    """Share of `points` inside at least one k-nearest-neighbour ball of `reference`."""
    radii = np.concatenate(
        [
            # Index k, not k - 1, because each point is its own nearest neighbour.
            np.partition(_squared_distances(reference[i : i + chunk], reference), k, axis=1)[:, k]
            for i in range(0, len(reference), chunk)
        ]
    )
    inside = [
        (_squared_distances(points[i : i + chunk], reference) <= radii).any(axis=1)
        for i in range(0, len(points), chunk)
    ]
    return float(np.concatenate(inside).mean())


def precision_recall(real: np.ndarray, fake: np.ndarray, k: int = 3) -> tuple[float, float]:
    """Improved precision (are samples realistic?) and recall (is real variety covered?).

    Kynkaanniemi et al., 2019.
    """
    real, fake = real.astype(np.float64), fake.astype(np.float64)
    return _coverage(fake, real, k), _coverage(real, fake, k)


class PCA:
    """Principal components of real images: a fixed feature space that favours no model."""

    def __init__(self, images: np.ndarray, components: int = 64):
        flat = images.reshape(len(images), -1).astype(np.float64)
        self.mean = flat.mean(0)
        if len(flat) < flat.shape[1]:  # same components, much faster for few images
            vectors = np.linalg.svd(flat - self.mean, full_matrices=False)[2].T
        else:
            vectors = np.linalg.eigh(np.cov(flat, rowvar=False))[1][:, ::-1]
        self.basis = vectors[:, :components]

    def transform(self, images: np.ndarray) -> np.ndarray:
        return (images.reshape(len(images), -1) - self.mean) @ self.basis

    def reconstruct(self, images: np.ndarray) -> np.ndarray:
        flat = self.transform(images) @ self.basis.T + self.mean
        return flat.reshape(images.shape)


def knn_predict(train: np.ndarray, labels: np.ndarray, points: np.ndarray, k: int = 5):
    """Majority label among the k nearest training points."""
    votes = [
        labels[np.argpartition(_squared_distances(points[i : i + 1000], train), k, axis=1)[:, :k]]
        for i in range(0, len(points), 1000)
    ]
    classes = int(labels.max()) + 1
    return np.array([np.bincount(row, minlength=classes).argmax() for row in np.concatenate(votes)])


def class_variety(
    real: np.ndarray, real_labels: np.ndarray, fake: np.ndarray, fake_labels: np.ndarray
) -> np.ndarray:
    """Per class: total feature variance of the fakes over that of the real images.

    Near 0 means the generator repeats one image for that class (mode collapse); 1 is ideal.
    """
    return np.array(
        [
            fake[fake_labels == c].var(axis=0).sum() / real[real_labels == c].var(axis=0).sum()
            for c in np.unique(real_labels)
        ]
    )


def sharpness(images: np.ndarray) -> float:
    """Mean variance of the Laplacian; blurry images score low."""
    gray = images.mean(axis=-1)
    laplacian = (
        gray[:, :-2, 1:-1]
        + gray[:, 2:, 1:-1]
        + gray[:, 1:-1, :-2]
        + gray[:, 1:-1, 2:]
        - 4 * gray[:, 1:-1, 1:-1]
    )
    return float(laplacian.var(axis=(1, 2)).mean())


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a random positive scores above a random negative (ties count half)."""
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auroc(scores, positive, rounds: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the AUROC, resampling images within each class."""
    rng = np.random.default_rng(seed)
    groups = np.flatnonzero(positive), np.flatnonzero(~positive)
    values = []
    for _ in range(rounds):
        picks = np.concatenate([rng.choice(g, len(g)) for g in groups])
        values.append(auroc(scores[picks], positive[picks]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
