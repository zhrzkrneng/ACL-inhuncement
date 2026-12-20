"""Reading a result cell: the per-seed files one variant wrote."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_cell(directory: str | Path) -> list[dict]:
    """Every seed's result in a cell, ordered by seed."""
    directory = Path(directory)
    runs = [json.loads(p.read_text()) for p in sorted(directory.glob("seed*.json"))]
    if not runs:
        raise FileNotFoundError(f"no seed*.json files in {directory}")
    return sorted(runs, key=lambda r: r["seed"])


def load_predictions(directory: str | Path, seeds: list[int]):
    """(uids, labels, predictions[seed, meme], probabilities[seed, meme, class]).

    Refuses seeds whose test memes differ in order or identity: stacking them
    would score each seed against someone else's labels.
    """
    directory = Path(directory)
    uids = labels = None
    stacks = []
    for seed in seeds:
        data = np.load(directory / f"seed{seed}.preds.npz", allow_pickle=False)
        if uids is None:
            uids, labels = data["uids"], data["labels"]
        elif not (np.array_equal(uids, data["uids"])):
            raise ValueError(f"{directory}: seed {seed} has a different test set")
        stacks.append(data["probabilities"])
    probabilities = np.stack(stacks)
    return uids, labels, probabilities.argmax(axis=2), probabilities


def values(runs: list[dict], metric: str, split: str = "test") -> np.ndarray:
    return np.array([run[split][metric] for run in runs], dtype=float)


def selections(runs: list[dict]) -> list[tuple[str, list[int], list[dict]]]:
    """Every selection the seeds of a cell can be compared on.

    -> [(metric, best epoch per seed, test metrics per seed)], the primary first,
    then each other selection that **every** seed has. A seed written before the
    others existed has none, and a mean over fewer seeds would not be comparable
    with the primary's, so then none of them is returned.
    """
    primary = runs[0]["select_metric"]
    found = [(primary, [r["best_epoch"] for r in runs], [r["test"] for r in runs])]
    shared = set.intersection(*(set(r.get("secondary_selection", {})) for r in runs))
    for metric in sorted(shared):
        chosen = [r["secondary_selection"][metric] for r in runs]
        found.append(
            (metric, [c["best_epoch"] for c in chosen], [c["test"] for c in chosen])
        )
    return found
