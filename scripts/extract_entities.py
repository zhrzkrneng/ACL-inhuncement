"""Find objects in each meme's image and names in its caption.

    python -m scripts.extract_entities --splits train valid test

Writes one JSON line per meme to features/bhm/entities/<split>.jsonl and a
meta.json naming the models, their commit hashes and the thresholds. Resumable:
memes already in the file are skipped, because a long CPU run can be killed
without notice.

transformers is imported inside the functions that need it, not at the top:
this module has to import on a machine that has torch without transformers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.bhm import SPLITS, image_path, load_records
from src.data.entities import (
    KINDS,
    append_rows,
    done_uids,
    keep_detections,
    keep_names,
)

DETECTOR = "hustvl/yolos-tiny"
NER = "sagorsarker/mbert-bengali-ner"
NO_CAPTION = "no caption"
# The checkpoint ships LABEL_0..LABEL_6 and its card does not say what they
# are. This is the WikiANN / XTREME order it was trained on. It was checked on
# sentences whose answer is known (a name comes out as B-PER then I-PER, a city
# as B-LOC), so it is an inference with evidence, not a documented fact.
TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def load_detector(name: str):
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForObjectDetection.from_pretrained(name).eval()
    return processor, model


def load_ner(name: str):
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        pipeline,
    )

    model = AutoModelForTokenClassification.from_pretrained(name)
    if model.config.num_labels != len(TAGS):
        raise ValueError(
            f"{name} has {model.config.num_labels} labels, not {len(TAGS)}"
        )
    model.config.id2label = dict(enumerate(TAGS))
    model.config.label2id = {tag: i for i, tag in enumerate(TAGS)}
    return pipeline(
        "token-classification",
        model=model,
        tokenizer=AutoTokenizer.from_pretrained(name),
        aggregation_strategy="simple",
        device=-1,
    )


@torch.no_grad()
def detect(processor, model, images: list[Image.Image], threshold: float) -> list[list]:
    inputs = processor(images=images, return_tensors="pt")
    outputs = model(**inputs)
    sizes = torch.tensor([im.size[::-1] for im in images])
    results = processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=sizes
    )
    id2label = model.config.id2label
    return [
        keep_detections(
            [id2label[int(i)] for i in r["labels"]],
            [float(s) for s in r["scores"]],
            threshold,
        )
        for r in results
    ]


def name_spans(ner, captions: list[str], threshold: float) -> list[list]:
    out = []
    for text in captions:
        if not text.strip() or text.strip().lower() == NO_CAPTION:
            out.append([])
            continue
        out.append(keep_names(ner(text), text, threshold))
    return out


def revision(obj) -> str | None:
    config = getattr(obj, "config", None) or getattr(
        getattr(obj, "model", None), "config", None
    )
    return getattr(config, "_commit_hash", None)


def write_meta(out: Path, kind: str, meta: dict) -> None:
    """Record what produced a kind's file, and refuse a different producer.

    Two NER models appended into one file would be indistinguishable later.
    """
    path = out / f"meta.{kind}.json"
    if path.exists():
        old = json.loads(path.read_text())
        for key in ("model", "threshold"):
            if old.get(key) != meta[key]:
                raise SystemExit(
                    f"{path} was written with {key}={old.get(key)!r}, now "
                    f"{meta[key]!r}. Use another --out, or delete the old files."
                )
        return
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/bhm")
    p.add_argument("--out", default="features/bhm/entities")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--parts", nargs="+", default=list(KINDS), choices=KINDS)
    p.add_argument("--ner", default=NER)
    p.add_argument("--det-threshold", type=float, default=0.7)
    p.add_argument("--name-threshold", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="first N memes per split")
    args = p.parse_args()

    import transformers

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    common = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    processor = detector = ner = None
    if "objects" in args.parts:
        processor, detector = load_detector(DETECTOR)
        write_meta(
            out,
            "objects",
            {
                **common,
                "model": DETECTOR,
                "revision": revision(detector),
                "threshold": args.det_threshold,
            },
        )
    if "names" in args.parts:
        ner = load_ner(args.ner)
        write_meta(
            out,
            "names",
            {
                **common,
                "model": args.ner,
                "revision": revision(ner),
                "threshold": args.name_threshold,
                "tags": TAGS,
            },
        )

    for split in args.splits:
        records = load_records(args.root, "task1", split)
        if args.limit:
            records = records[: args.limit]
        for kind in args.parts:
            have = done_uids(out, split, kind)
            todo = [r for r in records if r.uid not in have]
            print(f"{split}/{kind}: {len(have)} done, {len(todo)} to do", flush=True)
            t0 = time.time()
            for i in tqdm(range(0, len(todo), args.batch_size), desc=f"{split}/{kind}"):
                batch = todo[i : i + args.batch_size]
                if kind == "objects":
                    images = []
                    for r in batch:
                        with Image.open(image_path(args.root, r.uid)) as im:
                            images.append(im.convert("RGB"))
                    found = detect(processor, detector, images, args.det_threshold)
                else:
                    found = name_spans(
                        ner, [r.caption for r in batch], args.name_threshold
                    )
                append_rows(
                    out,
                    split,
                    kind,
                    [
                        {"uid": r.uid, "items": f}
                        for r, f in zip(batch, found, strict=True)
                    ],
                )
            print(
                f"{split}/{kind}: {len(todo)} memes in {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
