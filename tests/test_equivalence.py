import numpy as np
import pytest

from scripts.compare_cells import bootstrap_equivalent, tost_over_seeds


def test_a_tight_difference_near_zero_is_equivalent():
    rng = np.random.default_rng(0)
    a = 60 + rng.normal(0, 0.2, 10)
    assert tost_over_seeds(a, a + rng.normal(0.05, 0.1, 10), margin=2.0)["p"] < 0.05


def test_identical_differences_have_no_spread_and_do_not_warn():
    a = np.array([60.0, 61.0, 59.0])
    assert tost_over_seeds(a, a + 0.5, margin=2.0)["p"] == 0.0
    assert tost_over_seeds(a, a + 3.0, margin=2.0)["p"] == 1.0


def test_a_difference_beyond_the_margin_is_not():
    a = np.array([60.0, 60.1, 59.9, 60.0, 60.2])
    assert tost_over_seeds(a + 3.0, a, margin=2.0)["p"] > 0.5


def test_a_noisy_difference_cannot_be_called_equivalent():
    """Failing to find a difference is not finding none: noise must widen it."""
    rng = np.random.default_rng(1)
    a = 60 + rng.normal(0, 5, 5)
    b = 60 + rng.normal(0, 5, 5)
    assert tost_over_seeds(a, b, margin=2.0)["p"] > 0.05


def test_tost_refuses_bad_inputs():
    with pytest.raises(ValueError):
        tost_over_seeds(np.ones(3), np.ones(3), margin=0)
    with pytest.raises(ValueError):
        tost_over_seeds(np.ones(3), np.ones(4), margin=1)


def test_bootstrap_inclusion_uses_the_90_percent_interval():
    rng = np.random.default_rng(2)
    narrow = rng.normal(0.0, 0.5, 4000)
    wide = rng.normal(0.0, 3.0, 4000)
    assert bootstrap_equivalent(narrow, 2.0)["equivalent"]
    assert not bootstrap_equivalent(wide, 2.0)["equivalent"]
