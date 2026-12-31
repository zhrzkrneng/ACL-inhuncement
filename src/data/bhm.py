"""The Bengali Hateful Memes (BHM) corpus.

Hossain, Sharif, Hoque and Preum, "Deciphering Hate: Identifying Hateful Memes
and Their Targets", ACL 2024. MIT licensed, so a user may download it directly:
`scripts/download_bhm.py` fetches a pinned revision.

Two tasks share one set of memes:

- task1: is the meme hateful (2 classes)
- task2: whom does it target (4 classes), defined only for the hateful memes

Task 2 is exactly the hateful subset of task 1 in every split, which the tests
check rather than assume. That is why features are cached per meme and not per
task: a meme is encoded once and both tasks read the same row.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

# Class order is fixed here, not derived from the data, so an index means the
# same thing in every split and every run. task1's positive class is index 1.
TASKS: dict[str, tuple[str, ...]] = {
    "task1": ("non-hate", "hate"),
    # Individual, Organisation, Community, Society -- the paper's own order.
    "task2": ("TI", "TO", "TC", "TS"),
}
SPLITS = ("train", "valid", "test")
IMAGE_DIR = "Memes"
CSV_DIR = "data"

# Pinned so the numbers a run reports are tied to one version of the data.
DATASET_REPO = "Eftekhar/BHM-Bengali-Hateful-Memes"
DATASET_REVISION = "e42712a5e247ec85117415a63f92b7a08ff4da05"


@dataclass(frozen=True)
class Record:
    uid: str  # the image file name, unique within the corpus
    caption: str
    label: int


def class_names(task: str) -> tuple[str, ...]:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}, expected one of {tuple(TASKS)}")
    return TASKS[task]


def csv_path(root: str | Path, task: str, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    class_names(task)
    return Path(root) / CSV_DIR / f"{split}-{task}.csv"


def image_path(root: str | Path, uid: str) -> Path:
    return Path(root) / IMAGE_DIR / uid


def _clean(text: str) -> str:
    # Captions come from OCR and carry runs of spaces where lines were joined.
    return " ".join(text.split())


def load_records(root: str | Path, task: str, split: str) -> list[Record]:
    """Read one split, refusing anything that does not look like the corpus."""
    path = csv_path(root, task, split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/download_bhm.py first.")
    names = class_names(task)
    index = {name: i for i, name in enumerate(names)}

    records: list[Record] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_name", "Captions", "Labels"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: columns {reader.fieldnames}, need {required}")
        for line, row in enumerate(reader, start=2):
            uid = row["image_name"]
            label = row["Labels"].strip()
            if label not in index:
                raise ValueError(
                    f"{path}:{line}: label {label!r} is not one of {names}"
                )
            if uid in seen:
                raise ValueError(f"{path}:{line}: duplicate image {uid!r}")
            seen.add(uid)
            records.append(Record(uid, _clean(row["Captions"]), index[label]))
    if not records:
        raise ValueError(f"{path} holds no rows")
    return records


def label_map(root: str | Path, task: str, split: str) -> dict[str, int]:
    """image name -> class index, for one task and split."""
    return {r.uid: r.label for r in load_records(root, task, split)}


def missing_images(root: str | Path) -> dict[str, list[str]]:
    """Memes whose image file is absent, per split.

    Matching a split's row count to the published size is not a check that the
    images arrived: a mirror can carry every CSV row and a fraction of the
    files, and a download call still reports success. This counts the files the
    rows point at.
    """
    return {
        split: [
            r.uid
            for r in load_records(root, "task1", split)
            if not image_path(root, r.uid).exists()
        ]
        for split in SPLITS
    }


def task2_is_hate_subset(root: str | Path) -> dict[str, bool]:
    """Whether task 2 is exactly task 1's hateful memes, per split.

    Both tasks read one feature cache, joined by meme id, which is only sound
    if this holds. It is checked, not assumed.
    """
    hate = TASKS["task1"].index("hate")
    out = {}
    for split in SPLITS:
        task1 = {r.uid for r in load_records(root, "task1", split) if r.label == hate}
        task2 = {r.uid for r in load_records(root, "task2", split)}
        out[split] = task1 == task2
    return out
