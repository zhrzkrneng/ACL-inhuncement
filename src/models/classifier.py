"""Classification head over cached frozen features.

The encoders stay frozen, so the trainable part is small: one projection per
modality, the fusion, and a shallow MLP. The two towers may have different
widths (a CLIP vision tower and a language model, say), so each modality gets
its own input width and both are projected to `projection_dim`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ModelConfig
from .fusion import CrossModalFusion, fused_dim


class MemeClassifier(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        image_dim: int,
        text_dim: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"need at least two classes, got {num_classes}")
        self.config = config

        self.image_projection = nn.Linear(image_dim, config.projection_dim)
        self.text_projection = nn.Linear(text_dim, config.projection_dim)
        self.fusion = CrossModalFusion(config.fusion)

        layers: list[nn.Module] = []
        in_dim = fused_dim(config.fusion, config.projection_dim)
        for _ in range(config.num_pre_output_layers):
            layers += [
                nn.Linear(in_dim, config.pre_output_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            ]
            in_dim = config.pre_output_dim
        self.pre_output = nn.Sequential(*layers)
        self.output = nn.Linear(in_dim, num_classes)

    def forward(
        self, image_features: torch.Tensor, text_features: torch.Tensor
    ) -> torch.Tensor:
        image = self.image_projection(image_features)
        text = self.text_projection(text_features)
        return self.output(self.pre_output(self.fusion(image, text)))

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
