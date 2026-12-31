"""Images and captions for DORA.

No torchvision: CI does not install it, and the transform is five lines of PIL
and numpy. The arithmetic is the same as a torchvision `Resize((224, 224))`,
`ToTensor()`, `Normalize(...)` chain: a bilinear resize that squashes the meme to
a square (no crop), a scale to [0, 1], then a per-channel standardisation.

The released script standardises with ImageNet statistics although the encoder
is CLIP, which was trained with its own. That is reproduced by default and
`--normalisation clip` switches to CLIP's, so the effect can be measured rather
than assumed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.bhm import Record, image_path

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
# openai/clip-vit-base-patch32; the same constants transformers ships.
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
NORMALISATIONS = {"imagenet": IMAGENET, "clip": CLIP}
SIZE = 224


def load_image(path: Path, mean, std, size: int = SIZE) -> torch.Tensor:
    # convert("RGB"): a PNG with an alpha channel or a palette would otherwise
    # have 4 or 1 channels and fail the 3-channel standardisation.
    with Image.open(path) as handle:
        image = handle.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0  # (H, W, 3)
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


class MemeDataset(Dataset):
    """One split. `root` is the corpus root that `load_records` takes (the folder
    holding `data/` and `Memes/`), not the image folder. Yields the image tensor
    and the raw caption; tokenising is done per batch by `make_collate`, so this
    module never imports an encoder."""

    def __init__(
        self, records: list[Record], root: str | Path, normalisation: str = "imagenet"
    ):
        if normalisation not in NORMALISATIONS:
            raise ValueError(
                f"normalisation {normalisation!r}, want one of {list(NORMALISATIONS)}"
            )
        self.records = records
        self.root = Path(root)
        self.mean, self.std = NORMALISATIONS[normalisation]

    def __len__(self) -> int:
        return len(self.records)

    @property
    def uids(self) -> list[str]:
        return [r.uid for r in self.records]

    @property
    def labels(self) -> np.ndarray:
        return np.array([r.label for r in self.records], dtype=np.int64)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        return {
            "pixel_values": load_image(
                image_path(self.root, record.uid), self.mean, self.std
            ),
            "caption": record.caption,
            "label": record.label,
        }


def make_collate(tokenizer, max_len: int):
    """`tokenizer` is called as a Hugging Face tokenizer is; any object with that
    call signature works, which is how the tests avoid downloading one."""

    def collate(batch: list[dict]) -> dict:
        encoded = tokenizer(
            [item["caption"] for item in batch],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_len,
        )
        return {
            "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": torch.tensor([item["label"] for item in batch]),
        }

    return collate


def make_loader(
    dataset: MemeDataset,
    batch_size: int,
    collate,
    shuffle: bool,
    seed: int = 0,
    num_workers: int = 0,
) -> DataLoader:
    """A shuffling loader carries its own generator, so the engine can reseed it
    per epoch and a resumed run sees the order an uninterrupted one would."""
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        collate_fn=collate,
    )
