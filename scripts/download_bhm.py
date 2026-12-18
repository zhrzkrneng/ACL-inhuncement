"""Fetch the BHM corpus at the pinned revision and verify it.

    python -m scripts.download_bhm [--root data/bhm] [--check-only]

The corpus is MIT licensed, so unlike most hateful-meme data it may be fetched
directly. It is still kept out of version control (see .gitignore).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.bhm import (
    DATASET_REPO,
    DATASET_REVISION,
    SPLITS,
    TASKS,
    load_records,
    missing_images,
    task2_is_hate_subset,
)


def download(root: Path) -> None:
    # Imported here: huggingface_hub is only needed to fetch, not to verify.
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        local_dir=root,
        allow_patterns=["data/*", "Memes/*", "README.md"],
    )


def report(root: Path) -> bool:
    ok = True
    print(f"\ndataset {DATASET_REPO} @ {DATASET_REVISION[:10]}")
    for task, names in TASKS.items():
        print(f"\n{task}: classes {names}")
        for split in SPLITS:
            records = load_records(root, task, split)
            counts = {
                n: sum(r.label == i for r in records) for i, n in enumerate(names)
            }
            print(f"  {split:6s} {len(records):5d}  {counts}")

    print("\nimages referenced by the CSVs but absent from disk:")
    for split, absent in missing_images(root).items():
        flag = "ok" if not absent else f"MISSING {len(absent)} (first: {absent[:3]})"
        print(f"  {split:6s} {flag}")
        ok &= not absent

    print("\ntask 2 equals task 1's hateful memes:")
    for split, same in task2_is_hate_subset(root).items():
        print(f"  {split:6s} {same}")
        ok &= same
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/bhm"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if not args.check_only:
        download(args.root)
    if not report(args.root):
        sys.exit("the local copy is incomplete or inconsistent; see above")
    print("\nlocal copy verified")


if __name__ == "__main__":
    main()
