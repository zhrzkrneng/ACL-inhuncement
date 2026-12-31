"""Cached encoder features.

Encoding is the slow part and depends only on the encoder, never on the fusion
or the classifier, so it happens once and every later experiment reads tensors.

A cache file has to say what produced it:

- The directory is keyed by encoder name, which protects against reading one
  encoder's features as another's only until a file is moved, copied or
  re-downloaded. Written inside the file, the encoder can be checked.
- The transformers major version changes image features (5.x defaults to a
  different image processor than 4.x), so a cache whose recorded major version
  disagrees with the running one is refused rather than mixed.

Labels are not stored here. A cache holds image features, text features and the
meme ids for one split; labels are joined from the CSV at load time, which is
what lets two tasks share one encoding.

Nothing here imports transformers: versions are read from package metadata, and
training must not pull in an encoder.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch
from torch.utils.data import Dataset

PROVENANCE_PACKAGES = ("torch", "transformers")


class CacheMismatch(ValueError):
    """The cache was built by something other than what is being asked for."""


class ShardError(ValueError):
    """Shards on disk do not describe the split being encoded."""


def _major(version: str | None) -> str | None:
    if not version:
        return None
    head = version.split(".")[0]
    return head if head.isdigit() else None


def _versions() -> dict[str, str]:
    found = {}
    for package in PROVENANCE_PACKAGES:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue  # CI installs a subset; absence is not an error
    return found


class FeatureCache:
    """One split's image features, text features and meme ids on disk."""

    def __init__(self, directory: str | Path, split: str) -> None:
        self.split = split
        self.path = Path(directory) / f"{split}.pt"

    def exists(self) -> bool:
        return self.path.exists()

    def save(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        uids: list[str],
        encoder: str,
    ) -> None:
        if not (len(image_features) == len(text_features) == len(uids)):
            raise ValueError("image, text and uid counts disagree")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "image_features": image_features,
                "text_features": text_features,
                "uids": uids,
                "meta": {
                    "encoder": encoder,
                    "split": self.split,
                    "count": len(uids),
                    "image_dim": int(image_features.shape[1]),
                    "text_dim": int(text_features.shape[1]),
                    "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "versions": _versions(),
                },
            },
            self.path,
        )

    def load(self) -> dict:
        if not self.exists():
            raise FileNotFoundError(
                f"{self.path} not found. Run scripts/extract_features.py first."
            )
        return torch.load(self.path, map_location="cpu", weights_only=False)


def shard_path(directory: str | Path, split: str, start: int) -> Path:
    return Path(directory) / f"{split}.shard{start:06d}.pt"


def save_shard(
    directory: str | Path,
    split: str,
    start: int,
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    encoder: str,
) -> Path:
    """Write one contiguous piece of a split's features.

    Encoding on CPU takes a long time and a cloud container can be restarted
    without notice. With shards, a restart costs the shard in flight instead of
    the whole split.
    """
    path = shard_path(directory, split, start)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "image_features": image_features,
            "text_features": text_features,
            "start": start,
            "count": len(image_features),
            "encoder": encoder,
            "split": split,
        },
        path,
    )
    return path


def load_shards(directory: str | Path, split: str, encoder: str) -> list[dict]:
    """Every shard on disk for this split, in order, validated.

    A shard recorded against another encoder is refused, not ignored: encoding
    half a split with one encoder and half with another produces a plausible
    number and a meaningless one.
    """
    found = []
    for path in sorted(Path(directory).glob(f"{split}.shard*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("encoder") != encoder:
            raise ShardError(
                f"{path} was written from {payload.get('encoder')!r}, not "
                f"{encoder!r}. Delete the shards for this split and re-encode."
            )
        if payload.get("split") != split:
            raise ShardError(f"{path} holds split {payload.get('split')!r}")
        found.append(payload)

    found.sort(key=lambda p: p["start"])
    expected = 0
    for payload in found:
        if payload["start"] != expected:
            raise ShardError(
                f"{split}: shards do not tile from 0 -- expected one at "
                f"{expected}, found one at {payload['start']}. This happens "
                "when the shard size changes between runs; delete them and "
                "re-encode."
            )
        expected += payload["count"]
    return found


def clear_shards(directory: str | Path, split: str) -> int:
    paths = list(Path(directory).glob(f"{split}.shard*.pt"))
    for path in paths:
        path.unlink()
    return len(paths)


class FeatureDataset(Dataset):
    """Cached features for the memes named in `labels`.

    `labels` maps meme id to class index. Only memes it names are kept, in the
    cache's order, so task 2 (a subset of task 1) reads the same cache as task 1.
    A label for a meme the cache does not hold is an error: silently training
    on fewer memes than the split has gives a number comparable with nothing.
    """

    def __init__(
        self,
        directory: str | Path,
        split: str,
        labels: Mapping[str, int],
        expect_encoder: str | None = None,
    ) -> None:
        cache = FeatureCache(directory, split)
        payload = cache.load()
        self.meta: dict = payload.get("meta") or {}

        recorded = self.meta.get("encoder")
        if expect_encoder and recorded and recorded != expect_encoder:
            raise CacheMismatch(
                f"{cache.path} was written from {recorded!r}, but this run "
                f"expects {expect_encoder!r}. The directory name is not "
                "evidence: check which features this file really holds."
            )

        cached_major = _major((self.meta.get("versions") or {}).get("transformers"))
        running_major = _major(_versions().get("transformers"))
        if cached_major and running_major and cached_major != running_major:
            raise CacheMismatch(
                f"{cache.path} was encoded under transformers {cached_major}.x "
                f"and this run has {running_major}.x. Image features are not the "
                "same across that boundary; re-extract under the running version."
            )

        uids: list[str] = list(payload["uids"])
        for key in ("image_features", "text_features"):
            if len(payload[key]) != len(uids):
                raise ValueError(f"{cache.path}: {key} and uids differ in length")

        position = {uid: i for i, uid in enumerate(uids)}
        missing = sorted(set(labels) - set(position))
        if missing:
            raise ValueError(
                f"{cache.path} holds no features for {len(missing)} labelled "
                f"memes in split {split!r} (first: {missing[:3]}). The cache "
                "was built from a different version of the data."
            )
        keep = [i for i, uid in enumerate(uids) if uid in labels]

        self.uids: list[str] = [uids[i] for i in keep]
        self.image_features: torch.Tensor = payload["image_features"][keep]
        self.text_features: torch.Tensor = payload["text_features"][keep]
        self.labels: torch.Tensor = torch.tensor(
            [labels[uid] for uid in self.uids], dtype=torch.long
        )
        # Zero-width until set_knowledge is called, so one code path serves
        # runs with and without it: the model ignores a width of zero.
        self.knowledge: torch.Tensor = torch.zeros(len(self.uids), 0)

    @property
    def image_dim(self) -> int:
        return int(self.image_features.shape[1])

    @property
    def text_dim(self) -> int:
        return int(self.text_features.shape[1])

    @property
    def knowledge_dim(self) -> int:
        return int(self.knowledge.shape[1])

    def set_knowledge(self, values) -> None:
        """Attach one row per meme, in the order of `self.uids`."""
        tensor = torch.as_tensor(values, dtype=torch.float32)
        if tensor.ndim != 2 or tensor.shape[0] != len(self.uids):
            raise ValueError(
                f"knowledge must be {len(self.uids)} x d, got {tuple(tensor.shape)}"
            )
        self.knowledge = tensor

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return (
            self.image_features[index],
            self.text_features[index],
            self.knowledge[index],
            self.labels[index],
        )
