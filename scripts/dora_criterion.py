"""The reproduction criterion of docs/dora-reproduction-plan.md, as code.

    python -m scripts.dora_criterion runs/bhm/task2/dora/released

The plan fixes it before any result: the reproduction is **consistent** if the
paper's weighted F1 lies within the mean plus or minus two standard deviations of
five seeds, and **not reproduced** otherwise, with the gap reported in both
weighted and macro F1. It is applied to each selection the cell has (the primary,
validation accuracy, and the two added by amendment 1), so a claim in the paper
and the statistic behind it cannot drift apart.

The statistics come from the raw per-seed values, with the sample standard
deviation (ddof=1). With fewer than five seeds the verdict is printed as
provisional, because the criterion is defined for five.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._cells import load_cell, selections

# What the BHM paper reports for DORA (one run each): Table 3 and Table 4.
PAPER = {
    "task1": {"weighted_f1": 71.8, "macro_f1": None},
    "task2": {"weighted_f1": 72.0, "macro_f1": 45.0},
}
SEEDS = 5


def verdict(values: np.ndarray, paper: float) -> dict:
    """The criterion for one selection. `values` are per-seed weighted F1, in %."""
    mean = float(np.mean(values))
    if len(values) < 2:
        return {"mean": mean, "sd": float("nan"), "label": "undefined (one seed)"}
    sd = float(np.std(values, ddof=1))
    inside = mean - 2 * sd <= paper <= mean + 2 * sd
    label = "consistent" if inside else "not reproduced"
    if len(values) < SEEDS:
        label = f"provisional: {label} ({len(values)} of {SEEDS} seeds)"
    return {
        "mean": mean,
        "sd": sd,
        "low": mean - 2 * sd,
        "high": mean + 2 * sd,
        "label": label,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", type=Path)
    args = parser.parse_args()

    runs = load_cell(args.cell)
    paper = PAPER[runs[0]["task"]]
    print(f"{args.cell}  ({len(runs)} seeds: {[r['seed'] for r in runs]})")
    print(
        f"paper: weighted F1 {paper['weighted_f1']}"
        + (f", macro F1 {paper['macro_f1']}" if paper["macro_f1"] else "")
        + "\n"
    )
    for metric, epochs, tests in selections(runs):
        weighted = np.array([t["weighted_f1"] for t in tests], dtype=float) * 100
        macro = np.array([t["macro_f1"] for t in tests], dtype=float) * 100
        found = verdict(weighted, paper["weighted_f1"])
        role = "primary" if metric == runs[0]["select_metric"] else "secondary"
        print(f"selected on val {metric} ({role}), best epochs {epochs}")
        print(f"  weighted F1 {found['mean']:.2f} +/- {found['sd']:.2f}", end="")
        if "low" in found:
            print(f"   mean +/- 2 sd = [{found['low']:.2f}, {found['high']:.2f}]")
        else:
            print()
        print(f"  verdict: {found['label']}")
        gap = found["mean"] - paper["weighted_f1"]
        print(f"  gap to the paper, weighted F1: {gap:+.2f}")
        if paper["macro_f1"] is not None:
            print(
                f"  macro F1 {np.mean(macro):.2f} +/- "
                f"{np.std(macro, ddof=1) if len(macro) > 1 else float('nan'):.2f}"
                f"; gap to the paper: {np.mean(macro) - paper['macro_f1']:+.2f}"
            )
        print()


if __name__ == "__main__":
    main()
