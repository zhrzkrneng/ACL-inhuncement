"""Token pooling, kept free of transformers so it can be tested without it."""

from __future__ import annotations

import torch


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token states over real tokens only.

    Padding positions are excluded: averaging them in would make a meme's
    feature depend on how long the longest caption in its batch happens to be.
    """
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    total = (hidden * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp(min=1.0)
    return total / count
