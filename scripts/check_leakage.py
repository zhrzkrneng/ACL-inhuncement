"""Find evaluation memes that have a near-identical twin in the training split.

    python -m scripts.check_leakage --config configs/clip_b32.yaml

File names being disjoint across splits does not mean the memes are: the same
meme collected from two pages gets two names. This compares the cached image
features, and for each pair above the threshold prints whether the captions
are also identical and whether the two memes carry the same label.

A high cosine similarity has two readings, the same image or a shared template
with different text, so the caption comparison is what tells them apart. The
threshold is a heuristic, not a definition of "duplicate".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data.bhm import TASKS, load_records
from src.data.features import FeatureCache
from src.utils.similarity import nearest


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--threshold", type=float, default=0.99)
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    args = parser.parse_args()

    config = load_config(args.config)
    root = config.data.root
    train = FeatureCache(config.feature_dir, config.data.train_split).load()
    train_rec = {r.uid: r for r in load_records(root, "task1", "train")}
    t2_train = {r.uid: r for r in load_records(root, "task2", "train")}
    hate = TASKS["task1"].index("hate")

    for split in args.splits:
        cache = FeatureCache(config.feature_dir, split).load()
        recs = {r.uid: r for r in load_records(root, "task1", split)}
        t2 = {r.uid: r for r in load_records(root, "task2", split)}
        best, index = nearest(train["image_features"], cache["image_features"])
        hits = torch.nonzero(best >= args.threshold).flatten().tolist()

        print(
            f"\n{split}: {len(hits)} of {len(best)} memes have a train image "
            f"at cosine >= {args.threshold}"
        )
        same_caption = same_label = 0
        for i in hits:
            u, v = cache["uids"][i], train["uids"][index[i]]
            a, b = recs[u], train_rec[v]
            caption_equal = _norm(a.caption) == _norm(b.caption)
            same_caption += caption_equal
            same_label += a.label == b.label
            t2_note = ""
            if u in t2:
                twin = t2_train[v].label if v in t2_train else None
                t2_note = f" task2 class {t2[u].label} vs {twin}"
            print(
                f"  cos {best[i]:.4f}  {u} ~ {v}  captions identical: "
                f"{caption_equal}  hateful {a.label == hate} vs {b.label == hate}"
                f"{t2_note}"
            )
        print(
            f"  identical captions: {same_caption}/{len(hits)}   "
            f"same task-1 label: {same_label}/{len(hits)}"
        )
        in_t2 = sum(cache["uids"][i] in t2 for i in hits)
        print(f"  of these, in task 2 (hateful memes): {in_t2} of {len(t2)}")


if __name__ == "__main__":
    main()
