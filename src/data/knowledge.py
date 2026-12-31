"""Knowledge features built from the cached object detections.

No model library is imported here: the detector ran once, in
scripts/extract_entities.py, and training only reads what it wrote.

Variants, fixed in docs/knowledge-plan.md before any model was trained:

  objects    80 values, log(1 + count) per COCO class
  person     1 value,   log(1 + number of persons)
  nonperson  79 values, the same as objects with person removed

A control permutes the rows across memes inside each split with a fixed seed.
It keeps the feature distribution and breaks the link to the meme, so a gain
that survives it is extra input width and not knowledge.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .entities import read_rows

# The 80 classes of hustvl/yolos-tiny, read from its config (N/A ids removed).
COCO_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

VARIANTS = ("objects", "person", "nonperson")
CONTROLS = ("none", "shuffled")
SHUFFLE_SEED = 12345
_SPLIT_OFFSET = {"train": 0, "valid": 1, "test": 2}
_INDEX = {name: i for i, name in enumerate(COCO_CLASSES)}
_PERSON = _INDEX["person"]


def dim(variant: str) -> int:
    _check(variant)
    return {"objects": len(COCO_CLASSES), "person": 1, "nonperson": 79}[variant]


def _check(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"knowledge must be one of {VARIANTS}, not {variant!r}")


def vector(items: list[dict], variant: str) -> np.ndarray:
    """One meme's feature vector from its detections."""
    _check(variant)
    counts = np.zeros(len(COCO_CLASSES), dtype=np.float64)
    for d in items:
        counts[_INDEX[d["label"]]] += 1  # KeyError on an unknown class is wanted
    logged = np.log1p(counts)
    if variant == "objects":
        out = logged
    elif variant == "person":
        out = logged[[_PERSON]]
    else:
        out = np.delete(logged, _PERSON)
    return out.astype(np.float32)


def matrix(
    directory: str | Path,
    split: str,
    uids: list[str],
    variant: str,
    control: str = "none",
) -> np.ndarray:
    """Rows in the order of `uids`. A meme with no stored row is an error:
    a silent zero row would be indistinguishable from "no objects found"."""
    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}, not {control!r}")
    by_uid = {r["uid"]: r["items"] for r in read_rows(directory, split, "objects")}
    missing = [u for u in uids if u not in by_uid]
    if missing:
        raise ValueError(
            f"{directory}: no object detections for {len(missing)} memes in "
            f"{split!r} (first: {missing[:3]}). Run scripts.extract_entities."
        )
    out = np.stack([vector(by_uid[u], variant) for u in uids])
    if control == "shuffled":
        rng = np.random.default_rng(SHUFFLE_SEED + _SPLIT_OFFSET[split])
        out = out[rng.permutation(len(out))]
    return out


def provenance(directory: str | Path) -> dict:
    """What produced the detections, for the result file."""
    path = Path(directory) / "meta.objects.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: the detections have no record")
    meta = json.loads(path.read_text(encoding="utf-8"))
    return {k: meta.get(k) for k in ("model", "revision", "threshold")}
