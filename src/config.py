"""Experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

ENCODER_KINDS = ("clip", "split")
SELECT_METRICS = ("macro_f1", "weighted_f1", "accuracy")
CLASS_WEIGHTINGS = ("none", "balanced")
KNOWLEDGE = ("none", "objects", "person", "nonperson")
KNOWLEDGE_CONTROLS = ("none", "shuffled")


@dataclass
class EncoderConfig:
    """Which frozen encoders to extract features from.

    - "clip": one checkpoint serves both modalities (`name` is its HuggingFace
      id). The text tower is English-only, so on Bengali captions this is the
      configuration whose weakness the Hate-CLIPper paper predicts.
    - "split": the image tower comes from `image_model` and the text tower from
      an unrelated checkpoint `text_model`, mean-pooled over tokens. This is
      the pairing the BHM paper uses (a CLIP vision tower with XGLM), except
      that here both stay frozen. `name` is then only a label.
    """

    name: str = "openai/clip-vit-base-patch32"
    kind: str = "clip"
    image_model: str = ""
    text_model: str = ""
    max_text_length: int = 77
    batch_size: int = 32
    trust_remote_code: bool = False


@dataclass
class ModelConfig:
    fusion: str = "concat"  # concat | align | cross
    projection_dim: int = 1024
    pre_output_dim: int = 1024
    num_pre_output_layers: int = 1
    dropout: float = 0.1
    # External knowledge from the cached object detections, see
    # docs/knowledge-plan.md. "none" leaves the model exactly as it was.
    knowledge: str = "none"  # none | objects | person | nonperson
    knowledge_control: str = "none"  # none | shuffled


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 0.1
    seed: int = 0
    num_workers: int = 0
    device: str = "auto"  # auto | cuda | cpu
    # What picks the checkpoint on validation. Fixed before any result was
    # seen: macro F1, because the BHM target task is dominated by one class and
    # weighted F1 barely moves when the small classes are wrong.
    select_metric: str = "macro_f1"
    class_weighting: str = "none"  # none | balanced


@dataclass
class DataConfig:
    name: str = "bhm"
    task: str = "task1"  # task1: hateful or not | task2: who is targeted
    root: Path = Path("data/bhm")
    feature_root: Path = Path("features")
    entities_dir: Path = Path("features/bhm/entities")
    train_split: str = "train"
    val_split: str = "valid"
    test_split: str = "test"


@dataclass
class Config:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output_dir: Path = Path("runs")

    @property
    def encoder_slug(self) -> str:
        """The encoder's name as one path component.

        One property, used by both the feature cache and the result path, so
        the two can never disagree about which directory an encoder owns.
        """
        return self.encoder.name.replace("/", "__")

    @property
    def feature_dir(self) -> Path:
        """Cache location, keyed by encoder so variants never collide.

        Deliberately not keyed by task: features depend on the encoder and the
        meme, never on which label is being predicted, so both tasks read the
        same files and nothing is encoded twice.
        """
        return self.data.feature_root / self.data.name / self.encoder_slug


def _build(cls: type, values: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for key, value in values.items():
        if known[key].type is Path or known[key].type == "Path":
            value = Path(value)
        kwargs[key] = value
    return cls(**kwargs)


def validate(config: Config) -> None:
    """Fail on a misspelt choice now rather than after an hour of encoding."""
    if config.encoder.kind not in ENCODER_KINDS:
        raise ValueError(
            f"encoder.kind {config.encoder.kind!r}, expected one of {ENCODER_KINDS}"
        )
    if config.encoder.kind == "split" and not (
        config.encoder.image_model and config.encoder.text_model
    ):
        raise ValueError('encoder.kind "split" needs image_model and text_model')
    if config.train.select_metric not in SELECT_METRICS:
        raise ValueError(
            f"train.select_metric {config.train.select_metric!r}, "
            f"expected one of {SELECT_METRICS}"
        )
    if config.model.knowledge not in KNOWLEDGE:
        raise ValueError(
            f"model.knowledge {config.model.knowledge!r}, expected one of {KNOWLEDGE}"
        )
    if config.model.knowledge_control not in KNOWLEDGE_CONTROLS:
        raise ValueError(
            f"model.knowledge_control {config.model.knowledge_control!r}, "
            f"expected one of {KNOWLEDGE_CONTROLS}"
        )
    if config.model.knowledge_control != "none" and config.model.knowledge == "none":
        raise ValueError("knowledge_control needs a knowledge variant to permute")
    if config.train.class_weighting not in CLASS_WEIGHTINGS:
        raise ValueError(
            f"train.class_weighting {config.train.class_weighting!r}, "
            f"expected one of {CLASS_WEIGHTINGS}"
        )


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    sections = {
        "encoder": EncoderConfig,
        "model": ModelConfig,
        "train": TrainConfig,
        "data": DataConfig,
    }
    kwargs: dict[str, Any] = {}
    for key, cls in sections.items():
        kwargs[key] = _build(cls, raw.pop(key, {}) or {})
    if "output_dir" in raw:
        kwargs["output_dir"] = Path(raw.pop("output_dir"))
    if raw:
        raise ValueError(f"unknown top-level config keys: {sorted(raw)}")

    config = Config(**kwargs)
    validate(config)
    return config
