import numpy as np
import pytest

from medgen.metrics import (
    PCA,
    auroc,
    bootstrap_auroc,
    class_variety,
    frechet_distance,
    knn_predict,
    precision_recall,
    sharpness,
)


def test_frechet_is_zero_for_identical_sets():
    x = np.random.default_rng(0).normal(size=(500, 8))
    assert frechet_distance(x, x) == pytest.approx(0, abs=1e-6)


def test_frechet_matches_closed_form():
    # Scaling by s and shifting by d gives |mean change|^2 + (s - 1)^2 * Tr(cov).
    x = np.random.default_rng(0).normal(size=(500, 4))
    x -= x.mean(0)
    expected = 4 * 2.0**2 + (3 - 1) ** 2 * np.trace(np.cov(x, rowvar=False))
    assert frechet_distance(x, 3 * x + 2.0) == pytest.approx(expected)


def test_precision_recall_separates_quality_from_variety():
    rng = np.random.default_rng(0)
    real = np.concatenate([rng.normal(0, 1, (300, 4)), rng.normal(50, 1, (300, 4))])

    precision, recall = precision_recall(real, rng.normal(0, 1, (600, 4)))  # one mode missing
    assert precision > 0.8
    assert recall < 0.6

    precision, recall = precision_recall(real, rng.normal(500, 1, (600, 4)))  # nothing realistic
    assert precision == recall == 0


def test_auroc_counts_ordered_pairs():
    positive = np.array([False, False, True, True])
    assert auroc(np.array([1, 2, 3, 4]), positive) == 1.0
    assert auroc(np.array([1, 3, 2, 4]), positive) == 0.75
    assert auroc(np.array([5, 5, 5, 5]), positive) == 0.5


def test_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(0)
    positive = np.arange(300) % 2 == 0
    scores = rng.normal(size=300) + positive
    low, high = bootstrap_auroc(scores, positive, rounds=200)
    assert low < auroc(scores, positive) < high


def test_pca_is_exact_on_low_rank_images():
    rng = np.random.default_rng(0)
    images = (rng.normal(size=(50, 3)) @ rng.normal(size=(3, 48))).reshape(50, 4, 4, 3)
    np.testing.assert_allclose(PCA(images, 3).reconstruct(images), images, atol=1e-8)
    assert np.abs(PCA(images, 1).reconstruct(images) - images).max() > 0.1


def test_knn_predict():
    train = np.concatenate([np.zeros((10, 2)), np.full((10, 2), 9.0)])
    labels = np.repeat([0, 1], 10)
    assert knn_predict(train, labels, np.array([[1.0, 0.0], [8.0, 9.0]])).tolist() == [0, 1]


def test_sharpness_drops_with_blur():
    sharp = np.random.default_rng(0).random((4, 28, 28, 3))
    blurred = (sharp + np.roll(sharp, 1, axis=1) + np.roll(sharp, 1, axis=2)) / 3
    assert sharpness(blurred) < sharpness(sharp)


def test_pca_gives_the_same_components_for_few_and_many_images():
    images = np.random.default_rng(0).normal(size=(40, 4, 4, 3)) * np.arange(1, 4)
    few = PCA(images, 5)  # 40 images, 48 pixels: SVD
    many = PCA(np.concatenate([images, images]), 5)  # 80 images: eigendecomposition
    np.testing.assert_allclose(few.reconstruct(images), many.reconstruct(images), atol=1e-8)


def test_class_variety_exposes_a_collapsed_class():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 200)
    real, fake = rng.normal(size=(2, 400, 4))
    fake[labels == 1] = 0.5  # the second class is always the same point
    variety = class_variety(real, labels, fake, labels)
    assert variety[0] == pytest.approx(1, abs=0.2)
    assert variety[1] == pytest.approx(0, abs=1e-9)
