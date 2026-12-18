"""Stand-in encoders and loaders, so DORA's loop is tested without a download.

Everything here is synthetic. A number it produces says nothing about any model.
"""

from __future__ import annotations

import torch
from torch import nn

from src.data.bhm import SPLITS, class_names, load_records
from src.dora.data import MemeDataset, make_collate, make_loader
from src.dora.model import DORA

WIDTH, IMAGE_DIM = 16, 8


class TinyImage(nn.Module):
    def __init__(self, out=IMAGE_DIM):
        super().__init__()
        self.linear = nn.Linear(3, out)

    def forward(self, pixels):
        return self.linear(pixels.mean(dim=(2, 3)))


class TinyText(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.embedding = nn.Embedding(20, width)

    def forward(self, ids, mask):
        return self.embedding(ids)


class FakeTokenizer:
    """Maps "caption 7" to ids [1, 9, 0, ...]: digits become ids, words become 1."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append(kwargs)
        n = kwargs["max_length"]
        ids = torch.zeros(len(texts), n, dtype=torch.long)
        mask = torch.zeros(len(texts), n, dtype=torch.long)
        for row, text in enumerate(texts):
            words = text.split()[:n]
            for col, word in enumerate(words):
                ids[row, col] = int(word) % 15 + 2 if word.isdigit() else 1
            mask[row, : len(words)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def tiny_model(task: str, seed: int = 0) -> DORA:
    torch.manual_seed(seed)
    n_outputs = 1 if task == "task1" else len(class_names(task))
    return DORA(
        TinyImage(), TinyText(), n_outputs, heads=2, width=WIDTH, image_dim=IMAGE_DIM
    )


def loaders(root, task: str, batch_size: int = 4, seed: int = 0):
    """-> (train, val, test loaders, test uids, train labels)"""
    datasets = {s: MemeDataset(load_records(root, task, s), root) for s in SPLITS}
    collate = make_collate(FakeTokenizer(), 50)
    return (
        make_loader(datasets["train"], batch_size, collate, shuffle=True, seed=seed),
        make_loader(datasets["valid"], batch_size, collate, shuffle=False),
        make_loader(datasets["test"], batch_size, collate, shuffle=False),
        datasets["test"].uids,
        datasets["train"].labels,
    )
