"""Encode every meme once and cache the features.

    python -m scripts.extract_features --config configs/task1.yaml

Features depend on the encoder and the meme, not on the task, so this runs once
per encoder and both tasks read the result. It writes a shard every
--shard-size memes and resumes from whatever is on disk, because a long CPU run
can be killed without notice.

The encoder module is imported inside build_encoder, not at the top: importing
it pulls in transformers, and a module-level import here would break test
collection on a machine that has torch without it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config, load_config
from src.data.bhm import SPLITS, image_path, load_records
from src.data.features import (
    FeatureCache,
    clear_shards,
    load_shards,
    save_shard,
)
from src.utils.device import resolve_device

if TYPE_CHECKING:
    from src.encoders import Encoder


def build_encoder(config, device):
    from src.encoders import build_encoder as factory

    return factory(config, device)


def _open(path: Path) -> Image.Image:
    # A file that will not decode stops the run with its name: dropping it
    # would shrink the split and nothing downstream would notice.
    try:
        return Image.open(path).convert("RGB")
    except Exception as error:
        raise RuntimeError(f"cannot read {path}: {error}") from error


def encode_split(
    config: Config,
    encoder: Encoder,
    split: str,
    shard_size: int,
    limit: int | None,
) -> None:
    directory = config.feature_dir
    # task1's rows are every meme in the split; task2 is a subset of them.
    records = load_records(config.data.root, "task1", split)
    if limit:
        records = records[:limit]
    name = config.encoder.name

    if FeatureCache(directory, split).exists() and not limit:
        print(f"{split}: cache exists, skipping")
        return
    if limit:
        # A limited run is a smoke test; it must not leave shards that a real
        # run would later try to resume from.
        clear_shards(directory, split)

    done = sum(s["count"] for s in load_shards(directory, split, name))
    if done:
        print(f"{split}: resuming from {done}/{len(records)}")

    started = time.time()
    batch = config.encoder.batch_size
    for start in range(done, len(records), shard_size):
        chunk = records[start : start + shard_size]
        images, texts = [], []
        for offset in tqdm(
            range(0, len(chunk), batch),
            desc=f"{split} {start}-{start + len(chunk)}",
            leave=False,
        ):
            part = chunk[offset : offset + batch]
            images.append(
                encoder.encode_images(
                    [_open(image_path(config.data.root, r.uid)) for r in part]
                )
            )
            texts.append(encoder.encode_texts([r.caption for r in part]))
        save_shard(directory, split, start, torch.cat(images), torch.cat(texts), name)
        elapsed = time.time() - started
        print(f"{split}: {start + len(chunk)}/{len(records)} ({elapsed:.0f}s)")

    shards = load_shards(directory, split, name)
    image_features = torch.cat([s["image_features"] for s in shards])
    text_features = torch.cat([s["text_features"] for s in shards])
    if len(image_features) != len(records):
        raise RuntimeError(
            f"{split}: {len(image_features)} features for {len(records)}"
        )
    if limit:
        print(f"{split}: limited run, shards kept out of the final cache")
        clear_shards(directory, split)
        return
    FeatureCache(directory, split).save(
        image_features, text_features, [r.uid for r in records], name
    )
    clear_shards(directory, split)
    print(f"{split}: wrote cache ({len(records)} memes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument(
        "--limit", type=int, help="encode only the first N (smoke test)"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(config.train.device)
    print(f"encoder {config.encoder.name} ({config.encoder.kind}) on {device}")
    encoder = build_encoder(config.encoder, device)
    for split in args.splits:
        encode_split(config, encoder, split, args.shard_size, args.limit)


if __name__ == "__main__":
    main()
