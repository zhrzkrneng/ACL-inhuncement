"""DORA's fusion head and classifier, in the form the released script behaves.

Everything here needs only torch, so it is testable without downloading an
encoder. The two encoders are passed in (see `src/dora/encoders.py`).

Three behaviours of the released script are reproduced on purpose, because the
point of this module is to run the thing the paper's numbers could have come
from, and each is pinned by a test so that none can be "fixed" unnoticed:

* The image side is ONE vector (CLIP's pooled, projected output) that is copied
  across 50 positions, not a sequence of 50 patch tokens. The paper's text
  speaks of attention between visual and textual features; with a single image
  vector the "visual" query is the same at every position.
* The second attention branch takes its values from the image. Its attention
  weights sum to one over identical image values, so its output cannot depend on
  the caption. Only the first branch mixes the two modalities.
* The sequence is averaged over all 50 positions, padding included, and no
  attention mask is applied anywhere in the head.

Whether these matter for accuracy has not been measured; they matter for how the
result may be described.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

TOKENS = 50  # positions in the text sequence, and copies of the image vector


class ReleasedDORAHead(nn.Module):
    def __init__(
        self,
        n_outputs: int,
        heads: int = 2,
        width: int = 1024,
        image_dim: int = 512,
        tokens: int = TOKENS,
        attention_dropout: float = 0.1,
        dropout: float = 0.01,
    ):
        super().__init__()
        self.tokens = tokens
        self.visual_linear = nn.Linear(image_dim, width)
        # One attention module, used twice: the two branches share every weight.
        self.attention = nn.MultiheadAttention(
            width, heads, dropout=attention_dropout, batch_first=True
        )
        self.classifier = nn.Sequential(
            nn.Linear(4 * width, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_outputs),
            nn.Sigmoid(),  # also for several classes: outputs are not a softmax
        )

    def image_tokens(self, image_vector: torch.Tensor) -> torch.Tensor:
        """(batch, image_dim) -> (batch, tokens, width): one vector, repeated."""
        image = self.visual_linear(image_vector)
        return image.unsqueeze(1).expand(-1, self.tokens, -1)

    def branches(self, image_vector: torch.Tensor, text_tokens: torch.Tensor):
        """-> (first, second, image): the two attention outputs and the image slots."""
        if text_tokens.shape[1] != self.tokens:
            raise ValueError(
                f"text has {text_tokens.shape[1]} positions, the head expects "
                f"{self.tokens}; set max_len to {self.tokens}"
            )
        image = self.image_tokens(image_vector)
        first, _ = self.attention(image, text_tokens, text_tokens)  # values: text
        second, _ = self.attention(image, text_tokens, image)  # values: image
        return first, second, image

    def forward(
        self, image_vector: torch.Tensor, text_tokens: torch.Tensor
    ) -> torch.Tensor:
        first, second, image = self.branches(image_vector, text_tokens)
        fused = torch.cat([first, second, image, text_tokens], dim=2)
        return self.classifier(fused.mean(dim=1))


class DORA(nn.Module):
    """Frozen image encoder + fine-tuned text encoder + `ReleasedDORAHead`.

    `image_encoder(pixel_values) -> (batch, image_dim)` and
    `text_encoder(input_ids, attention_mask) -> (batch, tokens, width)`.
    """

    def __init__(
        self,
        image_encoder: nn.Module,
        text_encoder: nn.Module,
        n_outputs: int,
        heads: int = 2,
        width: int = 1024,
        image_dim: int = 512,
        tokens: int = TOKENS,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = False
        self.text_encoder = text_encoder
        self.head = ReleasedDORAHead(n_outputs, heads, width, image_dim, tokens)

    def train(self, mode: bool = True):
        super().train(mode)
        self.image_encoder.eval()  # frozen: never in training mode
        return self

    def forward(self, pixel_values, input_ids, attention_mask):
        with torch.no_grad():
            image_vector = self.image_encoder(pixel_values)
        text_tokens = self.text_encoder(input_ids, attention_mask)
        return self.head(image_vector, text_tokens)


def balanced_class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """n / (classes * count), the "balanced" rule. Every class must occur."""
    counts = np.bincount(labels, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"class counts {counts.tolist()}: a class has no example")
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


def make_loss(task: str, class_weights: torch.Tensor | None):
    """Task 1: BCE on the sigmoid output, unweighted. Task 2: class-weighted
    cross-entropy applied to outputs that already went through a sigmoid.

    Both are what the released script does. The second is unusual (a softmax is
    applied inside the loss to values confined to [0, 1], which flattens the
    logits) and is kept so that the reproduction is of the script, not of a
    cleaner model.
    """
    if task == "task1":
        bce = nn.BCELoss()
        return lambda outputs, labels: bce(outputs.squeeze(1), labels.float())
    ce = nn.CrossEntropyLoss(weight=class_weights)
    return lambda outputs, labels: ce(outputs, labels)


def to_probabilities(outputs: torch.Tensor, task: str) -> torch.Tensor:
    """Rows that sum to one, with the argmax unchanged, for the metrics code.

    Task 1 has one output, P(hate). Task 2's four sigmoid outputs are divided by
    their sum: that is a monotone rescaling per row, so predictions do not move.
    """
    if task == "task1":
        p = outputs.reshape(-1, 1)
        return torch.cat([1 - p, p], dim=1)
    total = outputs.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return outputs / total
