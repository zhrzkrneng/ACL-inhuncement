import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.utils.metrics import compute_metrics

NAMES4 = ("TI", "TO", "TC", "TS")


def one_hot(predictions, k):
    probs = np.full((len(predictions), k), 0.01)
    probs[np.arange(len(predictions)), predictions] = 0.97
    return probs


def test_perfect_prediction():
    labels = np.array([0, 1, 2, 3, 0, 1])
    m = compute_metrics(labels, one_hot(labels, 4), NAMES4)
    assert m.accuracy == m.macro_f1 == m.weighted_f1 == 1.0


def test_macro_f1_counts_a_class_that_is_never_predicted_as_zero():
    """Class 3 exists in the labels and is never predicted: it must pull macro down."""
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3])
    m = compute_metrics(
        labels, one_hot(np.array([0, 0, 0, 0, 1, 1, 2, 2, 0]), 4), NAMES4
    )
    assert m.per_class_f1["TS"] == 0.0
    assert m.macro_f1 == pytest.approx(np.mean([m.per_class_f1[n] for n in NAMES4]))
    assert m.macro_f1 < m.weighted_f1  # the small class hurts macro more


def test_a_class_absent_from_the_split_still_counts_in_the_macro_average():
    """Without labels= sklearn would average over three classes, not four."""
    labels = np.array([0, 0, 1, 1, 2, 2])
    predictions = np.array([0, 0, 1, 1, 2, 2])
    m = compute_metrics(labels, one_hot(predictions, 4), NAMES4)
    assert m.per_class_f1["TS"] == 0.0
    assert m.macro_f1 == pytest.approx(3 / 4)
    assert m.support["TS"] == 0


def test_matches_sklearn_on_random_data():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, 200)
    probs = rng.dirichlet(np.ones(4), 200)
    m = compute_metrics(labels, probs, NAMES4)
    preds = probs.argmax(1)
    assert m.macro_f1 == pytest.approx(f1_score(labels, preds, average="macro"))
    assert m.weighted_f1 == pytest.approx(f1_score(labels, preds, average="weighted"))


def test_binary_auroc_uses_the_positive_class_column():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]])
    assert compute_metrics(labels, probs, ("non-hate", "hate")).auroc == 1.0


def test_auroc_is_nan_when_a_class_is_missing_rather_than_wrong():
    labels = np.array([0, 0, 1, 1])
    m = compute_metrics(labels, one_hot(labels, 4), NAMES4)
    assert np.isnan(m.auroc)


def test_probability_shape_must_match_the_classes():
    with pytest.raises(ValueError, match="do not match"):
        compute_metrics(np.array([0, 1]), np.ones((2, 3)) / 3, NAMES4)


def test_support_is_reported_per_class():
    labels = np.array([0, 0, 0, 1, 3])
    m = compute_metrics(labels, one_hot(labels, 4), NAMES4)
    assert m.support == {"TI": 3, "TO": 1, "TC": 0, "TS": 1}
