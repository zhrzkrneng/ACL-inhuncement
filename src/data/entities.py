"""Entities extracted from memes, and the arithmetic done on them.

Nothing here imports a model library: the extractors live in
scripts/extract_entities.py, and this module only reads and counts what they
wrote, so training and the tests never need transformers.

One JSON object per meme, one file per split and kind, so that one extractor
can be replaced without redoing the other:

    <split>.objects.jsonl
        {"uid": "...", "items": [{"label": "person", "score": 0.93}]}
    <split>.names.jsonl
        {"uid": "...", "items": [{"text": "...", "type": "PER", "score": 0.99}]}
"""

from __future__ import annotations

import json
from pathlib import Path

NAME_TYPES = ("PER", "ORG", "LOC")
KINDS = ("objects", "names")


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")


def keep_detections(
    labels: list[str], scores: list[float], threshold: float
) -> list[dict]:
    """Detections at or above the threshold, highest score first."""
    kept = [
        {"label": label, "score": round(float(score), 4)}
        for label, score in zip(labels, scores, strict=True)
        if score >= threshold
    ]
    return sorted(kept, key=lambda d: -d["score"])


def _snap(caption: str, start: int, end: int) -> tuple[int, int]:
    """Trim whitespace from a span, then widen it to whole words."""
    while start < end and caption[start].isspace():
        start += 1
    while end > start and caption[end - 1].isspace():
        end -= 1
    if start >= end:  # nothing but whitespace: do not widen into a neighbour
        return start, start
    while start > 0 and not caption[start - 1].isspace():
        start -= 1
    while end < len(caption) and not caption[end].isspace():
        end += 1
    return start, end


def keep_names(
    spans: list[dict], caption: str, threshold: float, min_chars: int = 2
) -> list[dict]:
    """Whole-word name spans of a known type, in text order.

    Two things the tokenizer forces. Its offsets cut through Bengali words
    (it strips combining marks, so one word arrives as several pieces), so each
    span is snapped outward to word boundaries and spans of the same type that
    then overlap or touch are merged, keeping the lowest score. And its own
    `word` text is not used, for the same reason; the text is sliced from the
    original caption. Spans shorter than min_chars after snapping are dropped.
    """
    snapped = []
    for s in spans:
        kind = str(s.get("entity_group", "")).upper()
        if kind not in NAME_TYPES or float(s["score"]) < threshold:
            continue
        a, b = _snap(caption, int(s["start"]), int(s["end"]))
        snapped.append([a, b, kind, float(s["score"])])
    snapped.sort(key=lambda x: (x[0], x[1]))
    merged: list[list] = []
    for a, b, kind, score in snapped:
        last = merged[-1] if merged else None
        if last and last[2] == kind and a <= last[1]:
            last[1] = max(last[1], b)
            last[3] = min(last[3], score)
        else:
            merged.append([a, b, kind, score])
    return [
        {"text": caption[a:b].strip(), "type": kind, "score": round(score, 4)}
        for a, b, kind, score in merged
        if len(caption[a:b].strip()) >= min_chars
    ]


def _path(directory: str | Path, split: str, kind: str) -> Path:
    _check_kind(kind)
    return Path(directory) / f"{split}.{kind}.jsonl"


def read_rows(directory: str | Path, split: str, kind: str) -> list[dict]:
    path = _path(directory, split, kind)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_uids(directory: str | Path, split: str, kind: str) -> set[str]:
    return {r["uid"] for r in read_rows(directory, split, kind)}


def append_rows(directory: str | Path, split: str, kind: str, rows: list[dict]) -> None:
    """Append, so a killed run keeps everything it had finished."""
    path = _path(directory, split, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def coverage(rows: list[dict]) -> dict[str, float]:
    """How many memes carry at least one entity, from one kind's rows."""
    n = len(rows)
    with_any = sum(1 for r in rows if r["items"])
    total = sum(len(r["items"]) for r in rows)
    return {
        "memes": n,
        "with_any": with_any,
        "fraction": with_any / n if n else 0.0,
        "mean_per_meme": total / n if n else 0.0,
    }
