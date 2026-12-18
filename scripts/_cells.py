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
