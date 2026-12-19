"""Mean and standard deviation over seeds for one result cell.

    python -m scripts.summarise runs/bhm/task2/openai__clip-vit-base-patch32/concat

Sample standard deviation (ddof=1): the seeds are a sample of the
initialisations a method could have been run under, so the unbiased estimate is
the one that answers "how much does this move if I run it again".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._cells import load_cell

METRICS = ("accuracy", "macro_f1", "weighted_f1", "auroc")


def spread(array: np.ndarray) -> float:
    return float(np.nanstd(array, ddof=1)) if len(array) > 1 else float("nan")


def block(tests: list[dict]) -> None:
    """The metric table and the per-class table for one list of per-seed test dicts."""
    print(f"{'test metric':<14}{'mean':>9}{'sd':>8}")
    for metric in METRICS:
        v = np.array([test[metric] for test in tests], dtype=float) * 100
        print(f"{metric:<14}{np.nanmean(v):>9.2f}{spread(v):>8.2f}")

    names = list(tests[0]["per_class_f1"])
    support = tests[0]["support"]
    print(f"\n{'class':<10}{'support':>8}{'F1 mean':>10}{'sd':>8}")
    for name in names:
        v = np.array([test["per_class_f1"][name] for test in tests]) * 100
        print(f"{name:<10}{support[name]:>8}{v.mean():>10.2f}{spread(v):>8.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", type=Path)
    args = parser.parse_args()

    runs = load_cell(args.cell)
    print(f"{args.cell}  ({len(runs)} seeds: {[r['seed'] for r in runs]})")
    print(f"selected on val {runs[0]['select_metric']}, task {runs[0]['task']}\n")
    block([run["test"] for run in runs])

    # Other selections from the same training runs, when every seed has them.
    # A seed trained before they existed has none, and is not mixed in.
    shared = set.intersection(*(set(r.get("secondary_selection", {})) for r in runs))
    for metric in sorted(shared):
        chosen = [run["secondary_selection"][metric] for run in runs]
        print(
            f"\n--- the same runs, selected on val {metric} instead "
            f"(best epochs {[c['best_epoch'] for c in chosen]}) ---\n"
        )
        block([c["test"] for c in chosen])
    missing = [r["seed"] for r in runs if not r.get("secondary_selection")]
    if missing and len(missing) < len(runs):
        print(
            f"\nseeds {missing} were written before the other selections existed, "
            "so none of them is reported: a mean over fewer seeds would not be "
            "comparable with the primary."
        )


if __name__ == "__main__":
    main()
