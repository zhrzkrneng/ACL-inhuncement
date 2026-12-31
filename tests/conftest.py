"""Shared helpers: a synthetic BHM tree and a synthetic feature cache.

Synthetic data proves the plumbing works. Every number a test produces from it
says nothing about any model.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.bhm import TASKS
from src.data.features import FeatureCache

SIZES = {"train": 24, "valid": 8, "test": 12}


def _write_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_name", "Captions", "Labels"])
        writer.writerows(rows)


@pytest.fixture
def bhm_root(tmp_path: Path) -> Path:
    """A tiny corpus with the real layout: data/*.csv and Memes/*.jpg."""
    root = tmp_path / "bhm"
    targets = TASKS["task2"]
    for split, n in SIZES.items():
        rows1, rows2 = [], []
        for i in range(n):
            uid = f"{split}_{i}.jpg"
            (root / "Memes").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (i * 7 % 255, 0, 0)).save(root / "Memes" / uid)
            hateful = i % 2 == 0
            rows1.append((uid, f"caption  {i}", "hate" if hateful else "non-hate"))
            if hateful:
                rows2.append((uid, f"caption  {i}", targets[(i // 2) % len(targets)]))
        _write_csv(root / "data" / f"{split}-task1.csv", rows1)
        _write_csv(root / "data" / f"{split}-task2.csv", rows2)
    return root


def make_cache(
    directory: Path,
    split: str,
    uids: list[str],
    image_dim: int = 6,
    text_dim: int = 4,
    encoder: str = "test-encoder",
    seed: int = 0,
) -> None:
    g = torch.Generator().manual_seed(seed)
    FeatureCache(directory, split).save(
        torch.randn(len(uids), image_dim, generator=g),
        torch.randn(len(uids), text_dim, generator=g),
        uids,
        encoder,
    )
