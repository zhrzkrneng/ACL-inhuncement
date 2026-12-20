"""Train DORA on BHM, as the authors' released script behaves.

    python -m scripts.train_dora --task task1 --seed 0

One call trains one seed and writes `seed{N}.json` and `seed{N}.preds.npz` under
`runs/bhm/<task>/dora/released/`, the layout `scripts.summarise`,
`scripts.uncertainty` and `scripts.compare_cells` already read. A seed whose
result file exists is skipped, so an interrupted sweep is simply run again.

`--limit N` trains on a few memes for a smoke run and writes under `runs/smoke/`
instead. Those numbers prove the plumbing and say nothing about DORA.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.bhm import DATASET_REVISION, class_names, load_records
from src.dora.data import NORMALISATIONS, MemeDataset, make_collate, make_loader
from src.dora.engine import OPTIMIZERS, SCHEDULER_STEPS, SELECT_METRICS, Settings, fit
from src.dora.model import DORA, TOKENS, balanced_class_weights
from src.utils.device import resolve_device
from src.utils.seed import set_seed

VARIANT = "released"

# Reported beside the primary (`--select`, accuracy by default) from the same
# training run. Not part of the cell name: they change what is reported, not what
# is trained, and a seed with and without them is the same seed.
ALSO_SELECT = ("weighted_f1", "macro_f1")


def build_encoders():
    # A wrapper, not an inline import: it keeps transformers out of CI's import
    # path, and it leaves a name that tests can replace without downloading a model.
    from src.dora.encoders import build_encoders as build

    return build()


def encoder_versions() -> dict:
    try:
        from src.dora.encoders import versions

        return versions()
    except ImportError:
        return {}


# Settings that change what a seed's number means. A seed trained under any of
# them lands in its own cell: a one-epoch run must not become the sixth "seed" of
# the twenty-epoch cell that `summarise` then averages.
TRACKED = (
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "heads",
    "optimizer",
    "select",
    "scheduler_step",
    "normalisation",
)


def cell_name(args: argparse.Namespace) -> str:
    defaults = parse(["--task", args.task])
    changed = [
        f"{key}={getattr(args, key)}"
        for key in TRACKED
        if getattr(args, key) != getattr(defaults, key)
    ]
    return "+".join([VARIANT, *changed])


def result_dir(args: argparse.Namespace) -> Path:
    smoke = args.limit is not None
    return (
        Path(args.output_dir)
        / ("smoke" if smoke else "bhm")
        / args.task
        / "dora"
        / cell_name(args)
    )


def smoke_subset(records, n: int, n_classes: int):
    """First n records, taken round-robin over classes so every class appears."""
    by_class = [[r for r in records if r.label == c] for c in range(n_classes)]
    chosen, i = [], 0
    while len(chosen) < n and any(i < len(group) for group in by_class):
        chosen += [group[i] for group in by_class if i < len(group)]
        i += 1
    return chosen[:n]


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["task1", "task2"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", type=Path, default=Path("data/bhm"))
    p.add_argument("--output-dir", type=Path, default=Path("runs"))
    p.add_argument("--epochs", type=int, default=20)  # the paper's appendix A
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--max-len", type=int, default=TOKENS)
    p.add_argument("--optimizer", choices=OPTIMIZERS, default="madgrad")
    p.add_argument("--select", choices=SELECT_METRICS, default="accuracy")
    p.add_argument(
        "--also-select",
        nargs="*",
        choices=SELECT_METRICS,
        default=list(ALSO_SELECT),
        help="further selection metrics reported beside --select, from the same "
        "training run (see docs/dora-reproduction-plan.md, amendment 1)",
    )
    p.add_argument("--scheduler-step", choices=SCHEDULER_STEPS, default="epoch")
    p.add_argument("--normalisation", choices=list(NORMALISATIONS), default="imagenet")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--ckpt-dir", type=Path, help="write a checkpoint each epoch")
    p.add_argument("--limit", type=int, help="smoke run on this many memes per split")
    p.add_argument("--force", action="store_true", help="re-run an existing seed")
    p.add_argument("--log-every", type=int, default=200, help="steps between lines")
    p.add_argument("--print-cell", action="store_true", help="print the result folder")
    return p.parse_args(argv)


def main(argv=None) -> Path | None:
    args = parse(argv)
    smoke = args.limit is not None
    out = result_dir(args)
    if args.print_cell:
        print(out)
        return None
    result_path = out / f"seed{args.seed}.json"
    if result_path.exists() and not args.force:
        print(f"{result_path} exists; skipping (use --force to re-run)")
        return None
    if args.max_len != TOKENS:
        sys.exit(
            f"--max-len must be {TOKENS}: the head pairs 50 text and 50 image slots"
        )
    if smoke:
        print("SMOKE RUN: these numbers prove the plumbing and mean nothing else.")

    set_seed(args.seed)
    names = class_names(args.task)
    records = {
        split: load_records(args.data_root, args.task, split)
        for split in ("train", "valid", "test")
    }
    if smoke:
        records = {
            k: smoke_subset(v, args.limit, len(names)) for k, v in records.items()
        }

    image_encoder, text_encoder, tokenizer = build_encoders()
    device = resolve_device(args.device)
    model = DORA(
        image_encoder,
        text_encoder,
        n_outputs=1 if args.task == "task1" else len(names),
        heads=args.heads,
    ).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"{args.task} seed {args.seed} on {device}: "
        f"{trainable / 1e6:.1f}M trainable, {frozen / 1e6:.1f}M frozen parameters"
    )

    datasets = {
        s: MemeDataset(r, args.data_root, args.normalisation)
        for s, r in records.items()
    }
    collate = make_collate(tokenizer, args.max_len)
    common = {
        "batch_size": args.batch_size,
        "collate": collate,
        "num_workers": args.num_workers,
    }
    train_loader = make_loader(
        datasets["train"], shuffle=True, seed=args.seed, **common
    )
    val_loader = make_loader(datasets["valid"], shuffle=False, **common)
    test_loader = make_loader(datasets["test"], shuffle=False, **common)

    class_weights = None
    if args.task == "task2":
        class_weights = balanced_class_weights(datasets["train"].labels, len(names)).to(
            device
        )

    settings = Settings(
        task=args.task,
        class_names=names,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        select=args.select,
        also_select=tuple(args.also_select),
        scheduler_step=args.scheduler_step,
        seed=args.seed,
        ckpt_dir=args.ckpt_dir,
        log_every=args.log_every,
    )
    started = time.time()
    payload = fit(
        model,
        train_loader,
        val_loader,
        test_loader,
        settings,
        device,
        test_uids=datasets["test"].uids,
        class_weights=class_weights,
    )

    out.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(
            {
                "task": args.task,
                "encoder": "dora",
                "fusion": "dora-co-attention",
                "variant": VARIANT,
                "class_weighting": "balanced" if class_weights is not None else "none",
                "knowledge": "none",
                "knowledge_control": "none",
                "knowledge_source": None,
                "select_metric": args.select,
                "secondary_selection": {
                    metric: {
                        "best_epoch": other["best_epoch"],
                        "val": other["val"].as_dict(),
                        "test": other["test"].as_dict(),
                    }
                    for metric, other in payload["secondary"].items()
                },
                "epochs": args.epochs,
                "best_epoch": payload["best_epoch"],
                "seed": args.seed,
                "dataset_revision": DATASET_REVISION,
                "smoke": smoke,
                "val": payload["metrics"]["val"].as_dict(),
                "test": payload["metrics"]["test"].as_dict(),
                "settings": {
                    "optimizer": args.optimizer,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "batch_size": args.batch_size,
                    "heads": args.heads,
                    "max_len": args.max_len,
                    "scheduler_step": args.scheduler_step,
                    "normalisation": args.normalisation,
                },
                "trainable_parameters": trainable,
                "environment": {
                    "torch": torch.__version__,
                    "device": str(device),
                    "gpu": torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None,
                    **encoder_versions(),
                },
                "seconds": time.time() - started,
                "history": payload["history"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    predictions = dict(payload["predictions"])
    for metric, other in payload["secondary"].items():
        predictions[f"probabilities__{metric}"] = other["probabilities"]
    np.savez_compressed(out / f"seed{args.seed}.preds.npz", **predictions)
    print(f"wrote {result_path}")
    return result_path


if __name__ == "__main__":
    main()
