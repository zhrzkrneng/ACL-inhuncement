"""Uncertainty over the test set, not only over training seeds.

Seeds measure how much a number moves when training is repeated on a *fixed*
test set. They say nothing about how much it would move on another sample of
memes, and for a small test split that is the larger source. Task 2 of BHM has
266 test memes and one of its four classes has nine: a single meme moves that
class's F1 by tens of points, and the class is a quarter of macro F1.

A paired comparison of two systems that agrees across seeds can therefore still
sit inside the test-sampling noise. This module resamples the memes.

`macro_f1` here is written in numpy, not sklearn, because it runs thousands of
times; a test pins it to sklearn's value.
"""

from __future__ import annotations

import numpy as np


def _f1_and_support(
    labels: np.ndarray, predictions: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class F1 (an unseen, unpredicted class scores 0) and support."""
    confusion = np.bincount(
        labels * n_classes + predictions, minlength=n_classes * n_classes
    ).reshape(n_classes, n_classes)
    tp = np.diag(confusion).astype(float)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return f1, confusion.sum(axis=1).astype(float)


def macro_f1(labels: np.ndarray, predictions: np.ndarray, n_classes: int) -> float:
    """Macro F1 over all `n_classes`, scoring an unseen, unpredicted class as 0.

    Matches sklearn's f1_score(labels=range(n), average="macro",
    zero_division=0). The class set is pinned for the same reason it is in
    metrics.py: a class missing from a resample must count, not vanish.
    """
    f1, _ = _f1_and_support(labels, predictions, n_classes)
    return float(f1.mean())


def weighted_f1(labels: np.ndarray, predictions: np.ndarray, n_classes: int) -> float:
    """F1 averaged with each class weighted by its support, the BHM paper's measure.

    Matches sklearn's f1_score(labels=range(n), average="weighted",
    zero_division=0). Support is counted in the resample, so a class that a
    resample happens to miss carries no weight in it.
    """
    f1, support = _f1_and_support(labels, predictions, n_classes)
    return float((f1 * support).sum() / support.sum())


METRICS = {"macro_f1": macro_f1, "weighted_f1": weighted_f1}


def resample_indices(n: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_boot, n) indices drawn with replacement, reproducibly."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_metric(
    labels: np.ndarray,
    predictions: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 0,
    metric: str = "macro_f1",
) -> np.ndarray:
    """`metric` on `n_boot` resamples of the test memes, per seed.

    `predictions` is (seeds, memes). Every seed sees the same resamples, so a
    difference between two systems can be taken replicate by replicate. Returns
    (n_boot, seeds).
    """
    score = METRICS[metric]
    predictions = np.atleast_2d(predictions)
    indices = resample_indices(len(labels), n_boot, seed)
    out = np.empty((n_boot, len(predictions)))
    for b, idx in enumerate(indices):
        for s, preds in enumerate(predictions):
            out[b, s] = score(labels[idx], preds[idx], n_classes)
    return out


def bootstrap_macro_f1(
    labels: np.ndarray,
    predictions: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Macro F1 on `n_boot` resamples; see `bootstrap_metric`."""
    return bootstrap_metric(labels, predictions, n_classes, n_boot, seed)


def paired_bootstrap_difference(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """A minus B in seed-averaged macro F1, on `n_boot` shared resamples.

    Both systems are scored on the same resampled memes, which is what removes
    the part of the noise they share. Seeds are averaged within a system before
    differencing: the question is about the method, not about one initialisation.
    """
    a = bootstrap_macro_f1(labels, predictions_a, n_classes, n_boot, seed)
    b = bootstrap_macro_f1(labels, predictions_b, n_classes, n_boot, seed)
    return a.mean(axis=1) - b.mean(axis=1)


def percentile_interval(
    samples: np.ndarray, level: float = 0.95
) -> tuple[float, float]:
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)
