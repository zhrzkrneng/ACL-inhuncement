"""Split a result's noise into training noise and test-set noise.

    python -m scripts.uncertainty runs/bhm/task2/<encoder>/concat

Two standard deviations of one F1 measure are printed side by side (macro F1 by
default, `--metric weighted_f1` for the measure the BHM paper reports):

  seed sd       across training seeds, on the fixed test set
  test-set sd   across resamples of the test memes, with the seeds fixed

Whichever is larger is what limits a claim. A difference smaller than the
test-set sd would not be expected to replicate on another sample of memes, no
matter how many seeds agree on it.

The per-class table is the part to read for task 2: a class with nine test
memes has an F1 whose resampling sd is enormous, and it carries a quarter of
macro F1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._cells import load_cell, load_predictions, values
from src.utils.bootstrap import METRICS, bootstrap_metric, percentile_interval

Z = 1.959964  # 97.5th percentile of the standard normal


def per_class_bootstrap(
    labels: np.ndarray, predictions: np.ndarray, n_classes: int, n_boot: int, seed: int
) -> np.ndarray:
    """(n_boot, classes) F1 of each class on resampled memes, seed-averaged."""
    from src.utils.bootstrap import resample_indices

    out = np.zeros((n_boot, n_classes))
    for b, idx in enumerate(resample_indices(len(labels), n_boot, seed)):
        y = labels[idx]
        for preds in predictions:
            p = preds[idx]
            tp = np.bincount(y[y == p], minlength=n_classes).astype(float)
            fp = np.bincount(p, minlength=n_classes) - tp
            fn = np.bincount(y, minlength=n_classes) - tp
            den = 2 * tp + fp + fn
            out[b] += np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return out / len(predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", type=Path)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metric", choices=sorted(METRICS), default="macro_f1")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        help="use only these training seeds (default: every seed in the cell)",
    )
    args = parser.parse_args()

    runs = load_cell(args.cell)
    if args.seeds:
        missing = sorted(set(args.seeds) - {r["seed"] for r in runs})
        if missing:
            raise SystemExit(f"{args.cell}: no result for seeds {missing}")
        runs = [r for r in runs if r["seed"] in args.seeds]
    seeds = [r["seed"] for r in runs]
    names = list(runs[0]["test"]["per_class_f1"])
    support = runs[0]["test"]["support"]
    _, labels, predictions, _ = load_predictions(args.cell, seeds)
    k = len(names)

    macro = values(runs, args.metric) * 100
    seed_sd = float(np.std(macro, ddof=1)) if len(macro) > 1 else float("nan")
    boot = (
        bootstrap_metric(labels, predictions, k, args.n_boot, args.seed, args.metric)
        * 100
    )
    # Per-seed bootstrap sd, averaged: the test-set noise one run would carry.
    test_sd = float(boot.std(axis=0, ddof=1).mean())
    averaged = boot.mean(axis=1)
    low, high = percentile_interval(averaged)

    print(
        f"{args.cell}\n{len(runs)} seeds, {len(labels)} test memes, "
        f"{args.n_boot} resamples\n"
    )
    label = args.metric.replace("_", " ").replace("f1", "F1")
    print(f"{label} over seeds".ljust(28) + f"{macro.mean():6.2f}")
    print(f"  seed sd (training noise)  {seed_sd:6.2f}")
    print(f"  test-set sd (resampling)  {test_sd:6.2f}")
    print(f"  95% interval, seed-mean   [{low:.2f}, {high:.2f}]")
    ratio = test_sd / seed_sd if seed_sd and seed_sd == seed_sd else float("nan")
    print(f"  test-set / seed ratio     {ratio:6.1f}x")
    # Unpaired detectable gap: conservative, since two systems scored on the
    # same memes share part of this noise (scripts/compare_cells does that).
    print(
        f"  gap needed to see between two systems, unpaired: "
        f"~{Z * np.sqrt(2) * test_sd:.1f} points\n"
    )

    f1 = per_class_bootstrap(labels, predictions, k, args.n_boot, args.seed) * 100
    point = (
        np.array([[r["test"]["per_class_f1"][n] for n in names] for r in runs]).mean(
            axis=0
        )
        * 100
    )
    print(f"{'class':<8}{'support':>8}{'F1':>8}{'resample sd':>13}")
    for i, name in enumerate(names):
        print(
            f"{name:<8}{support[name]:>8}{point[i]:>8.1f}{f1[:, i].std(ddof=1):>13.1f}"
        )


if __name__ == "__main__":
    main()
