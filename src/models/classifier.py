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
        knowledge_dim: int = 0,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"need at least two classes, got {num_classes}")
        self.config = config

        self.image_projection = nn.Linear(image_dim, config.projection_dim)
        self.text_projection = nn.Linear(text_dim, config.projection_dim)
        self.fusion = CrossModalFusion(config.fusion)

        # Built only when there is knowledge, so a model without it consumes
        # the random stream exactly as before and old seeds reproduce.
        self.knowledge_projection: nn.Linear | None = None
        in_dim = fused_dim(config.fusion, config.projection_dim)
        if knowledge_dim:
            self.knowledge_projection = nn.Linear(knowledge_dim, config.projection_dim)
            in_dim += config.projection_dim

        layers: list[nn.Module] = []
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
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        knowledge: torch.Tensor | None = None,
    ) -> torch.Tensor:
        image = self.image_projection(image_features)
        text = self.text_projection(text_features)
        fused = self.fusion(image, text)
        if self.knowledge_projection is not None:
            if knowledge is None or knowledge.shape[-1] == 0:
                raise ValueError("this model was built with knowledge but got none")
            fused = torch.cat([fused, self.knowledge_projection(knowledge)], dim=-1)
        return self.output(self.pre_output(fused))

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
