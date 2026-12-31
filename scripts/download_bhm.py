"""Fetch the BHM corpus at the pinned revision and verify it.

    python -m scripts.download_bhm [--root data/bhm] [--workers 4] [--check-only]

The corpus is MIT licensed, so unlike most hateful-meme data it may be fetched
directly. It is still kept out of version control (see .gitignore).

The corpus is about 7,700 small files. The Hub meters three kinds of request
separately, per five minutes: on a free account 1,000 for its API and 5,000 for
"resolvers" (the /resolve/ file URLs). The Xet download path asks the API for a
fresh token for every file, so it reaches the 1,000 limit after about a thousand
files and answers HTTP 429. Plain resolver downloads avoid that bucket, which is
what the Hub's own rate-limit page advises, so Xet is switched off here unless
the caller already chose. Set ``HF_TOKEN`` as well: an anonymous address (a free
Colab notebook) gets lower limits. A 429 that still comes is waited out for the
time the Hub reports, and the download resumes, because files already on disk
are not fetched again.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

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

T = TypeVar("T")


def is_rate_limited(error: BaseException) -> bool:
    """True for the Hub's HTTP 429 and for nothing else."""
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None) == 429


def retry_after(error: BaseException, default: float, cap: float = 300.0) -> float:
    """Seconds the Hub says remain in its window, else ``default``.

    The Hub sends ``RateLimit: "api";r=0;t=123`` with a 429, where ``t`` is the
    seconds until the window resets.
    """
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    match = re.search(r";\s*t=(\d+)", str(headers.get("RateLimit", "")))
    wait = float(match.group(1)) + 1 if match else default
    return min(wait, cap)


def with_backoff(
    call: Callable[[], T],
    attempts: int = 12,
    pause: float = 30.0,
    cap: float = 300.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``call``, waiting and trying again only when the Hub says 429.

    Any other failure is raised at once: a wrong revision or a full disk would
    otherwise be retried for minutes and look like the same rate limit.
    """
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as error:
            if not is_rate_limited(error) or attempt == attempts:
                raise
            wait = retry_after(error, default=min(pause * attempt, cap), cap=cap)
            print(
                f"rate limited (attempt {attempt}/{attempts}); "
                f"waiting {wait:.0f}s, then resuming",
                flush=True,
            )
            sleep(wait)
    raise AssertionError("unreachable")


def download(root: Path, workers: int = 4) -> None:
    # Read when huggingface_hub is imported, so it has to be set first.
    # Read when huggingface_hub is imported, so it has to be set first.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Imported here: huggingface_hub is only needed to fetch, not to verify.
    from huggingface_hub import snapshot_download

    with_backoff(
        lambda: snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=root,
            allow_patterns=["data/*", "Memes/*", "README.md"],
            max_workers=workers,
        )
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
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="parallel file fetches; lower it if the Hub keeps answering 429",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if not args.check_only:
        download(args.root, args.workers)
    if not report(args.root):
        sys.exit("the local copy is incomplete or inconsistent; see above")
    print("\nlocal copy verified")


if __name__ == "__main__":
    main()
