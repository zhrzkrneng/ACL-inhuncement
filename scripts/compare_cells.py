"""Compare two result cells, with the test-set noise included.

    python -m scripts.compare_cells \
        --a runs/bhm/task2/<encoder>/align --b runs/bhm/task2/<encoder>/concat

Two answers to two different questions:

  paired t-test over seeds     is the difference reproducible, given this test set
  paired bootstrap over memes  would it replicate on another sample of memes

They can disagree, and when they do the bootstrap is the one to believe about
the claim: with enough seeds the t-test resolves differences far smaller than
the test set can support, because it treats the test set as the truth.

Both cells must have run the same seeds on the same test memes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._cells import load_cell, load_predictions, values
from src.utils.bootstrap import paired_bootstrap_difference, percentile_interval


def paired_over_seeds(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired t-test on per-seed differences, raw values and matched by seed."""
    if len(a) != len(b):
        raise ValueError("cells ran different numbers of seeds")
    if len(a) < 2:
        raise ValueError("need at least two seeds for a paired test")
    diff = a - b
    result = stats.ttest_1samp(diff, 0.0)
    sem = diff.std(ddof=1) / np.sqrt(len(diff))
    half = stats.t.ppf(0.975, len(diff) - 1) * sem
    return {
        "mean": float(diff.mean()),
        "low": float(diff.mean() - half),
        "high": float(diff.mean() + half),
        "p": float(result.pvalue),
        "df": len(diff) - 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--metric", default="macro_f1")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs_a, runs_b = load_cell(args.a), load_cell(args.b)
    seeds_a = [r["seed"] for r in runs_a]
    seeds_b = [r["seed"] for r in runs_b]
    if seeds_a != seeds_b:
        raise SystemExit(f"cells ran different seeds: {seeds_a} vs {seeds_b}")

    a = values(runs_a, args.metric) * 100
    b = values(runs_b, args.metric) * 100
    seed_test = paired_over_seeds(a, b)
    print(f"A {args.a}\nB {args.b}\nmetric {args.metric}, {len(a)} seeds\n")
    print(
        f"A {a.mean():.2f} +/- {a.std(ddof=1):.2f}    "
        f"B {b.mean():.2f} +/- {b.std(ddof=1):.2f}\n"
    )
    print("paired t-test over seeds")
    print(
        f"  A - B = {seed_test['mean']:+.2f}  95% CI "
        f"[{seed_test['low']:+.2f}, {seed_test['high']:+.2f}]  "
        f"t({seed_test['df']}) p = {seed_test['p']:.4f}"
    )

    if args.metric != "macro_f1":
        print("\n(the bootstrap over memes is implemented for macro_f1 only)")
        return
    uids_a, labels, preds_a, _ = load_predictions(args.a, seeds_a)
    uids_b, _, preds_b, _ = load_predictions(args.b, seeds_b)
    if not np.array_equal(uids_a, uids_b):
        raise SystemExit("the two cells scored different test memes")
    k = len(runs_a[0]["test"]["per_class_f1"])
    boot = (
        paired_bootstrap_difference(labels, preds_a, preds_b, k, args.n_boot, args.seed)
        * 100
    )
    low, high = percentile_interval(boot)
    share = float((boot > 0).mean())
    print("\npaired bootstrap over test memes")
    print(
        f"  A - B = {boot.mean():+.2f}  95% interval [{low:+.2f}, {high:+.2f}]  "
        f"A ahead in {share * 100:.1f}% of resamples"
    )
    verdict = "excludes" if (low > 0 or high < 0) else "INCLUDES"
    print(f"  the interval {verdict} zero")


if __name__ == "__main__":
    main()
