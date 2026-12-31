"""Evaluation metrics for a classification task with any number of classes.

The BHM paper reports weighted F1 as its primary measure. That choice matters
for task 2, where one class holds about three quarters of the test memes:
weighted F1 weights each class by its support, so it is close to the majority
class's F1 and barely registers the small classes. Macro F1 weights the classes
equally and is what a minority class can break. Both are computed, and so is
each class's F1 with its support, because "macro F1 rose" means nothing if the
class that moved has nine examples in the test split.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


@dataclass
class Metrics:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    auroc: float  # nan when a class is absent from the split
    per_class_f1: dict[str, float] = field(default_factory=dict)
    support: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"acc {self.accuracy * 100:.2f} | "
            f"macro-F1 {self.macro_f1 * 100:.2f} | "
            f"weighted-F1 {self.weighted_f1 * 100:.2f}"
        )


def compute_metrics(
    labels: np.ndarray, probabilities: np.ndarray, class_names: tuple[str, ...]
) -> Metrics:
    """`probabilities` has shape (examples, classes) and its rows sum to one."""
    n_classes = len(class_names)
    if probabilities.ndim != 2 or probabilities.shape[1] != n_classes:
        raise ValueError(
            f"probabilities {probabilities.shape} do not match "
            f"{n_classes} classes {class_names}"
        )
    predictions = probabilities.argmax(axis=1)
    every = list(range(n_classes))

    # labels= pins the class set: without it, a class that is absent from this
    # split and never predicted silently drops out of the macro average and the
    # number is an average over fewer classes than the task has.
    per_class = f1_score(
        labels, predictions, labels=every, average=None, zero_division=0
    )
    counts = np.bincount(labels, minlength=n_classes)

    present = len(np.unique(labels))
    if present < 2:
        auroc = float("nan")
    elif n_classes == 2:
        auroc = float(roc_auc_score(labels, probabilities[:, 1]))
    elif present < n_classes:
        auroc = float("nan")
    else:
        auroc = float(
            roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
        )

    return Metrics(
        accuracy=float(accuracy_score(labels, predictions)),
        macro_f1=float(
            f1_score(
                labels, predictions, labels=every, average="macro", zero_division=0
            )
        ),
        weighted_f1=float(
            f1_score(
                labels, predictions, labels=every, average="weighted", zero_division=0
            )
        ),
        auroc=auroc,
        per_class_f1={n: float(v) for n, v in zip(class_names, per_class, strict=True)},
        support={n: int(c) for n, c in zip(class_names, counts, strict=True)},
    )
