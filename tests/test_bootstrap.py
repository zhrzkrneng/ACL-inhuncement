import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.utils import bootstrap as bs


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        k = int(rng.integers(2, 6))
        y = rng.integers(0, k, 120)
        p = rng.integers(0, k, 120)
        expected = f1_score(y, p, labels=range(k), average="macro", zero_division=0)
        assert bs.macro_f1(y, p, k) == pytest.approx(expected)


def test_a_missing_class_counts_as_zero_not_as_absent():
    y = np.array([0, 0, 1, 1])
    assert bs.macro_f1(y, y, 4) == pytest.approx(0.5)  # 2 perfect classes of 4


def test_resamples_are_reproducible_and_seed_dependent():
    a = bs.resample_indices(50, 10, seed=1)
    assert np.array_equal(a, bs.resample_indices(50, 10, seed=1))
    assert not np.array_equal(a, bs.resample_indices(50, 10, seed=2))
    assert a.min() >= 0 and a.max() < 50


def test_identical_systems_have_zero_difference_in_every_resample():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 80)
    p = rng.integers(0, 3, (4, 80))
    diff = bs.paired_bootstrap_difference(y, p, p, 3, n_boot=50)
    assert np.all(diff == 0)


def test_a_clearly_better_system_has_an_interval_above_zero():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 3, 300)
    good = np.tile(y, (3, 1))
    noise = rng.integers(0, 3, (3, 300))
    diff = bs.paired_bootstrap_difference(y, good, noise, 3, n_boot=200)
    low, high = bs.percentile_interval(diff)
    assert low > 0.3


def test_a_nine_example_class_is_far_noisier_than_a_large_one():
    """The reason this module exists: resampling sd of F1 scales with 1/sqrt(n)."""
    rng = np.random.default_rng(5)
    labels = np.array([0] * 200 + [1] * 9)
    preds = labels.copy()
    flip = rng.choice(len(labels), 25, replace=False)
    preds[flip] = 1 - preds[flip]
    out = bs.bootstrap_macro_f1(labels, preds[None], 2, n_boot=400)
    assert out.std() > 0.02


def test_weighted_f1_matches_sklearn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        k = int(rng.integers(2, 6))
        y = rng.integers(0, k, 120)
        p = rng.integers(0, k, 120)
        expected = f1_score(y, p, labels=range(k), average="weighted", zero_division=0)
        assert bs.weighted_f1(y, p, k) == pytest.approx(expected)


def test_weighted_f1_gives_a_class_the_resample_misses_no_weight():
    y = np.array([0, 0, 0, 1])
    # Class 2 never occurs and is never predicted: it must not dilute the average.
    assert bs.weighted_f1(y, y, 3) == pytest.approx(1.0)
    assert bs.macro_f1(y, y, 3) == pytest.approx(2 / 3)


def test_the_two_measures_differ_when_classes_are_unbalanced():
    y = np.array([0] * 9 + [1])
    p = np.zeros(10, dtype=int)  # predicts only the majority class
    assert bs.weighted_f1(y, p, 2) > bs.macro_f1(y, p, 2) + 0.2


def test_bootstrap_metric_dispatches_on_the_name_and_keeps_the_old_one():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 90)
    preds = rng.integers(0, 3, (2, 90))
    macro = bs.bootstrap_metric(y, preds, 3, n_boot=50, metric="macro_f1")
    weighted = bs.bootstrap_metric(y, preds, 3, n_boot=50, metric="weighted_f1")
    assert np.array_equal(macro, bs.bootstrap_macro_f1(y, preds, 3, n_boot=50))
    assert not np.array_equal(macro, weighted)
    with pytest.raises(KeyError):
        bs.bootstrap_metric(y, preds, 3, n_boot=5, metric="accuracy")
