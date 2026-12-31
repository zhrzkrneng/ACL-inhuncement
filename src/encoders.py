"""Frozen encoders.

The encoder is deliberately the only place that knows about a specific model;
swapping one for another is a config change.

Two conventions, chosen by `EncoderConfig.kind`:

- "clip": one checkpoint, both towers, read through get_image_features and
  get_text_features.
- "split": a CLIP vision tower for images and a separate language model for
  text, mean-pooled over the non-padding tokens. The two widths differ, which
  the classifier handles by projecting each to a common width.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    CLIPModel,
)

from .config import EncoderConfig
from .utils.device import resolve_device
from .utils.pooling import mean_pool

__all__ = [
    "Encoder",
    "FrozenEncoder",
    "SplitEncoder",
    "build_encoder",
    "mean_pool",
    "resolve_device",
]


class Encoder(Protocol):
    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor: ...

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor: ...


def _freeze(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _as_features(output) -> torch.Tensor:
    """Take the joint-space embedding out of whatever the model returned.

    transformers 4.x returns a plain tensor from get_image_features; 5.x returns
    an object carrying the same embedding. Handling both keeps one requirements
    range working.
    """
    if torch.is_tensor(output):
        return output.float().cpu()
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(output, attr, None)
        if torch.is_tensor(value):
            return value.float().cpu()
    raise TypeError(
        f"cannot find an embedding tensor on a {type(output).__name__}; "
        "the installed transformers returns something this code does not know"
    )


class FrozenEncoder:
    """A CLIP-style dual encoder published as a single model."""

    def __init__(self, config: EncoderConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        kwargs = {"trust_remote_code": config.trust_remote_code}
        self.model = _freeze(AutoModel.from_pretrained(config.name, **kwargs), device)
        self.processor = AutoProcessor.from_pretrained(config.name, **kwargs)

        for attr in ("get_image_features", "get_text_features"):
            if not hasattr(self.model, attr):
                raise TypeError(f"{config.name} does not expose {attr}()")

    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return _as_features(self.model.get_image_features(**inputs))

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        inputs = self.processor(
            text=list(texts),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.config.max_text_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return _as_features(self.model.get_text_features(**inputs))


class SplitEncoder:
    """A CLIP vision tower for images and a separate language model for text."""

    def __init__(self, config: EncoderConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        kwargs = {"trust_remote_code": config.trust_remote_code}

        self.image_model = _freeze(
            CLIPModel.from_pretrained(config.image_model), device
        )
        self.image_processor = AutoImageProcessor.from_pretrained(config.image_model)

        self.text_model = _freeze(
            AutoModel.from_pretrained(config.text_model, **kwargs), device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.text_model, **kwargs)
        # Mean pooling is invariant to which side padding sits on, but a
        # decoder-only model reads positions, so pad on the right where the
        # real tokens start at position zero.
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        inputs = self.image_processor(images=list(images), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return _as_features(self.image_model.get_image_features(**inputs))

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_text_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        hidden = self.text_model(**inputs).last_hidden_state
        return mean_pool(hidden, inputs["attention_mask"]).float().cpu()


def build_encoder(config: EncoderConfig, device: torch.device) -> Encoder:
    if config.kind == "clip":
        return FrozenEncoder(config, device)
    if config.kind == "split":
        return SplitEncoder(config, device)
    raise ValueError(
        f'unknown encoder kind {config.kind!r}, expected "clip" or "split"'
    )
