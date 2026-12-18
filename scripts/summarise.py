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

from scripts._cells import load_cell, values

METRICS = ("accuracy", "macro_f1", "weighted_f1", "auroc")


def spread(array: np.ndarray) -> float:
    return float(np.nanstd(array, ddof=1)) if len(array) > 1 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", type=Path)
    args = parser.parse_args()

    runs = load_cell(args.cell)
    print(f"{args.cell}  ({len(runs)} seeds: {[r['seed'] for r in runs]})")
    print(f"selected on val {runs[0]['select_metric']}, task {runs[0]['task']}\n")

    print(f"{'test metric':<14}{'mean':>9}{'sd':>8}")
    for metric in METRICS:
        v = values(runs, metric) * 100
        print(f"{metric:<14}{np.nanmean(v):>9.2f}{spread(v):>8.2f}")

    names = list(runs[0]["test"]["per_class_f1"])
    support = runs[0]["test"]["support"]
    print(f"\n{'class':<10}{'support':>8}{'F1 mean':>10}{'sd':>8}")
    for name in names:
        v = np.array([r["test"]["per_class_f1"][name] for r in runs]) * 100
        print(f"{name:<10}{support[name]:>8}{v.mean():>10.2f}{spread(v):>8.2f}")


if __name__ == "__main__":
    main()
