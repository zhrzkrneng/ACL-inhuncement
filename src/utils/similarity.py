"""Nearest-neighbour similarity between two sets of feature vectors."""

from __future__ import annotations

import torch


def nearest(
    reference: torch.Tensor, queries: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """For each query row, the cosine similarity to its closest reference row.

    Returns (similarity, index into `reference`), both of length len(queries).
    Rows are L2-normalised first, so the scale of the encoder does not matter.
    """
    if reference.shape[1] != queries.shape[1]:
        raise ValueError(
            f"feature widths differ: {reference.shape[1]} vs {queries.shape[1]}"
        )
    ref = reference / reference.norm(dim=1, keepdim=True).clamp(min=1e-12)
    qry = queries / queries.norm(dim=1, keepdim=True).clamp(min=1e-12)
    best, index = (qry @ ref.T).max(dim=1)
    return best, index
