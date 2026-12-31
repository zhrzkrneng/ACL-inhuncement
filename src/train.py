"""Train a classifier over cached encoder features.

python -m src.train --config configs/task2.yaml [--seed 1] [--fusion align]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config, load_config, validate
from .data import knowledge
from .data.bhm import DATASET_REVISION, class_names, label_map
from .data.features import FeatureDataset
from .evaluate import evaluate, predict
from .models import MemeClassifier
from .utils.device import resolve_device
from .utils.metrics import Metrics, compute_metrics
from .utils.seed import set_seed


def build_datasets(config: Config) -> dict[str, FeatureDataset]:
    """One dataset per split, each joined to this task's labels."""
    # The encoder name is passed so a cache that records a different one is
    # refused rather than trained on. The path alone is not evidence.
    splits = {
        "train": config.data.train_split,
        "val": config.data.val_split,
        "test": config.data.test_split,
    }
    datasets = {
        key: FeatureDataset(
            config.feature_dir,
            split,
            label_map(config.data.root, config.data.task, split),
            config.encoder.name,
        )
        for key, split in splits.items()
    }
    if config.model.knowledge != "none":
        for key, split in splits.items():
            datasets[key].set_knowledge(
                knowledge.matrix(
                    config.data.entities_dir,
                    split,
                    datasets[key].uids,
                    config.model.knowledge,
                    config.model.knowledge_control,
                )
            )
    return datasets


def class_weights(
    labels: torch.Tensor, n_classes: int, mode: str
) -> torch.Tensor | None:
    """Inverse-frequency weights from the TRAIN labels, or None for no weighting.

    n / (k * count): a class holding 1/k of the examples gets weight 1. Computed
    from the training split only; validation and test class frequencies are not
    something training may look at.
    """
    if mode == "none":
        return None
    counts = torch.bincount(labels, minlength=n_classes).float()
    if (counts == 0).any():
        raise ValueError("a class has no training examples; cannot weight it")
    return len(labels) / (n_classes * counts)


def train_and_keep(config: Config) -> tuple[nn.Module, dict]:
    """Train, select on validation, and return the selected model and results.

    The test split is read once, at the end, with the selected weights.
    """
    set_seed(config.train.seed)
    device = resolve_device(config.train.device)
    names = class_names(config.data.task)

    datasets = build_datasets(config)
    common = {
        "batch_size": config.train.batch_size,
        "num_workers": config.train.num_workers,
    }
    train_loader = DataLoader(datasets["train"], shuffle=True, **common)
    val_loader = DataLoader(datasets["val"], shuffle=False, **common)
    test_loader = DataLoader(datasets["test"], shuffle=False, **common)

    model = MemeClassifier(
        config.model,
        datasets["train"].image_dim,
        datasets["train"].text_dim,
        num_classes=len(names),
        knowledge_dim=datasets["train"].knowledge_dim,
    ).to(device)
    print(
        f"task={config.data.task} classes={names} fusion={config.model.fusion} "
        f"trainable params={model.trainable_parameters():,} device={device}"
    )

    weight = class_weights(
        datasets["train"].labels, len(names), config.train.class_weighting
    )
    criterion = nn.CrossEntropyLoss(
        weight=None if weight is None else weight.to(device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )

    select = config.train.select_metric
    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_val: Metrics | None = None
    best_epoch = 0

    for epoch in range(1, config.train.epochs + 1):
        model.train()
        running = 0.0
        for image_features, text_features, extra, labels in tqdm(
            train_loader, desc=f"epoch {epoch}/{config.train.epochs}", leave=False
        ):
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                image_features.to(device), text_features.to(device), extra.to(device)
            )
            loss = criterion(logits, labels.to(device))
            loss.backward()
            if config.train.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()
            running += loss.item() * labels.size(0)

        val_metrics = evaluate(model, val_loader, device, names)
        score = getattr(val_metrics, select)
        print(
            f"epoch {epoch:>3} loss {running / len(datasets['train']):.4f} | "
            f"val {val_metrics}"
        )
        if score > best_score:
            best_score, best_val, best_epoch = score, val_metrics, epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    if best_state is None or best_val is None:
        raise RuntimeError("training produced no checkpoint; was epochs set to 0?")

    model.load_state_dict(best_state)
    test_labels, test_probs = predict(model, test_loader, device)
    test_metrics = compute_metrics(test_labels, test_probs, names)
    print(f"selected epoch {best_epoch} on val {select}={best_score:.4f}")
    print(f"test {test_metrics}")

    payload = {
        "metrics": {"val": best_val, "test": test_metrics},
        "best_epoch": best_epoch,
        "predictions": {
            "uids": np.array(datasets["test"].uids),
            "labels": test_labels,
            "probabilities": test_probs,
        },
    }
    return model, payload


def cell_name(config: Config) -> str:
    """The part of a result path that says which variant this is.

    Fusion alone is not enough once class weighting is a choice: a weighted run
    would land on the unweighted run's seed files and the summary would average
    whichever happened to be there.
    """
    name = config.model.fusion
    if config.model.knowledge != "none":
        name += f"+{config.model.knowledge}"
        if config.model.knowledge_control != "none":
            name += f"-{config.model.knowledge_control}"
    if config.train.class_weighting != "none":
        name += f"-{config.train.class_weighting}"
    return name


def result_dir(config: Config) -> Path:
    return (
        config.output_dir
        / config.data.name
        / config.data.task
        / config.encoder_slug
        / cell_name(config)
    )


def write_result(config: Config, payload: dict) -> Path:
    output = result_dir(config)
    output.mkdir(parents=True, exist_ok=True)
    seed = config.train.seed
    path = output / f"seed{seed}.json"
    path.write_text(
        json.dumps(
            {
                "task": config.data.task,
                "encoder": config.encoder.name,
                "fusion": config.model.fusion,
                "class_weighting": config.train.class_weighting,
                "knowledge": config.model.knowledge,
                "knowledge_control": config.model.knowledge_control,
                "knowledge_source": (
                    knowledge.provenance(config.data.entities_dir)
                    if config.model.knowledge != "none"
                    else None
                ),
                "select_metric": config.train.select_metric,
                "epochs": config.train.epochs,
                "best_epoch": payload["best_epoch"],
                "seed": seed,
                "dataset_revision": DATASET_REVISION,
                "val": payload["metrics"]["val"].as_dict(),
                "test": payload["metrics"]["test"].as_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Per-meme test predictions, so uncertainty over the test set can be
    # estimated later without re-training.
    np.savez_compressed(output / f"seed{seed}.preds.npz", **payload["predictions"])
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, help="override the config seed")
    parser.add_argument("--fusion", help="override the config fusion variant")
    parser.add_argument("--task", help="override the config task")
    parser.add_argument("--class-weighting", help="none | balanced")
    parser.add_argument("--knowledge", help="none | objects | person | nonperson")
    parser.add_argument("--knowledge-control", help="none | shuffled")
    parser.add_argument("--epochs", type=int, help="override the epoch count")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config.train.seed = args.seed
    if args.fusion is not None:
        config.model.fusion = args.fusion
    if args.task is not None:
        config.data.task = args.task
    if args.class_weighting is not None:
        config.train.class_weighting = args.class_weighting
    if args.epochs is not None:
        config.train.epochs = args.epochs
    if args.knowledge is not None:
        config.model.knowledge = args.knowledge
    if args.knowledge_control is not None:
        config.model.knowledge_control = args.knowledge_control
    validate(config)

    _, payload = train_and_keep(config)
    print(f"wrote {write_result(config, payload)}")


if __name__ == "__main__":
    main()
