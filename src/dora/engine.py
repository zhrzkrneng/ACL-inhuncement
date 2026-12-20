"""Training loop for DORA: select on validation, touch test once per selection.

Imports torch only. The encoders live in `src/dora/encoders.py` and are built by
the script, so this module runs in CI against tiny stand-in encoders.

Four things here are deliberate:

* The test split is evaluated after the loop and never inside it, with the
  checkpoint that scored best on validation. One training run can carry several
  selection metrics (`Settings.also_select`), each declared before the run: the
  first is the primary, the others are reported beside it. The test split is
  evaluated once per *distinct* selected epoch, so two metrics that agree on an
  epoch share one evaluation.
* The weights of every epoch that some metric currently prefers live on disk,
  not in memory: a 569M-parameter state is 2.3 GB, and three of them in the 12 GB
  of a free Colab session would be a crash at epoch 15.
* The shuffle order of epoch e depends only on (seed, e), and the run can write
  a checkpoint every epoch, so a run that is killed (a Kaggle session ends, a
  container restarts) resumes into the order and the dropout stream an
  uninterrupted run would have had.
* A checkpoint records what produced it, and resuming under different settings
  is refused instead of silently continued.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.dora.model import make_loss, to_probabilities
from src.utils.metrics import Metrics, compute_metrics

SELECT_METRICS = ("accuracy", "weighted_f1", "macro_f1")
OPTIMIZERS = ("madgrad", "adamw", "sgd")
SCHEDULER_STEPS = ("epoch", "batch")


@dataclass
class Settings:
    task: str
    class_names: tuple[str, ...]
    epochs: int = 20
    lr: float = 2e-5
    weight_decay: float = 0.0
    optimizer: str = "madgrad"
    select: str = "accuracy"
    also_select: tuple[str, ...] = ()
    scheduler_step: str = "epoch"
    seed: int = 0
    log_every: int = 200
    ckpt_dir: Path | None = None

    def __post_init__(self):
        if self.select not in SELECT_METRICS:
            raise ValueError(f"select {self.select!r}, want one of {SELECT_METRICS}")
        for metric in self.also_select:
            if metric not in SELECT_METRICS:
                raise ValueError(
                    f"also_select {metric!r}, want one of {SELECT_METRICS}"
                )
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer {self.optimizer!r}, want one of {OPTIMIZERS}")
        if self.scheduler_step not in SCHEDULER_STEPS:
            raise ValueError(
                f"scheduler_step {self.scheduler_step!r}, want one of {SCHEDULER_STEPS}"
            )

    @property
    def selections(self) -> tuple[str, ...]:
        """The primary metric first, then the others, each once."""
        others = [m for m in dict.fromkeys(self.also_select) if m != self.select]
        return (self.select, *others)

    def fingerprint(self) -> dict:
        return {
            "task": self.task,
            "epochs": self.epochs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "select": self.select,
            "also_select": list(self.selections[1:]),
            "scheduler_step": self.scheduler_step,
            "seed": self.seed,
        }


def build_optimizer(parameters, name: str, lr: float, weight_decay: float):
    if name == "madgrad":
        # Imported here: madgrad is needed only to train, and CI does not have it.
        from madgrad import MADGRAD

        return MADGRAD(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    return torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay)


def trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The weights that training changes. The frozen image encoder is left out: it
    is reloaded from its checkpoint, and it is not what a checkpoint is for."""
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def load_trainable(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    named = dict(model.named_parameters())
    unknown = set(state) - set(named)
    if unknown:
        raise KeyError(f"checkpoint has weights the model lacks: {sorted(unknown)[:3]}")
    with torch.no_grad():
        for name, tensor in state.items():
            named[name].copy_(tensor)


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, settings: Settings, device, loss_fn):
    """-> (Metrics, labels, probabilities, mean loss), in loader order."""
    model.eval()
    labels, probabilities, total, seen = [], [], 0.0, 0
    for batch in loader:
        batch = _to_device(batch, device)
        outputs = model(
            batch["pixel_values"], batch["input_ids"], batch["attention_mask"]
        )
        size = len(batch["labels"])
        total += loss_fn(outputs, batch["labels"]).item() * size
        seen += size
        labels.append(batch["labels"].cpu().numpy())
        probabilities.append(to_probabilities(outputs, settings.task).cpu().numpy())
    labels = np.concatenate(labels)
    probabilities = np.concatenate(probabilities)
    metrics = compute_metrics(labels, probabilities, settings.class_names)
    return metrics, labels, probabilities, total / seen


def _save(path: Path, parts: dict) -> None:
    # Write beside the target and rename, so a kill mid-write leaves the previous
    # checkpoint intact rather than a truncated file.
    temporary = path.with_name(path.name + ".tmp")
    torch.save(parts, temporary)
    os.replace(temporary, path)


def _rng_state() -> dict:
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {"cpu": torch.get_rng_state(), "cuda": cuda}


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _best_path(directory: Path, epoch: int) -> Path:
    return directory / f"best_e{epoch:03d}.pt"


def fit(
    model,
    train_loader,
    val_loader,
    test_loader,
    settings: Settings,
    device,
    test_uids: list[str],
    class_weights: torch.Tensor | None = None,
    log=print,
) -> dict:
    """Train, select on validation, evaluate test after the loop. Returns a payload
    shaped like `src.train`'s, plus the per-epoch history and, for each metric in
    `settings.also_select`, what that selection would have reported."""
    if settings.ckpt_dir:
        Path(settings.ckpt_dir).mkdir(parents=True, exist_ok=True)
        return _fit(
            model, train_loader, val_loader, test_loader, settings, device,
            test_uids, class_weights, log, Path(settings.ckpt_dir),
        )  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="dora-best-") as scratch:
        return _fit(
            model, train_loader, val_loader, test_loader, settings, device,
            test_uids, class_weights, log, Path(scratch),
        )  # fmt: skip


def _fit(
    model,
    train_loader,
    val_loader,
    test_loader,
    settings: Settings,
    device,
    test_uids: list[str],
    class_weights,
    log,
    state_dir: Path,
) -> dict:
    loss_fn = make_loss(settings.task, class_weights)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(
        parameters, settings.optimizer, settings.lr, settings.weight_decay
    )
    total_steps = settings.epochs * len(train_loader)
    # Linear decay to zero with no warmup. Stepped per epoch (the released
    # script's behaviour) the rate barely moves: after all epochs it has used
    # epochs / (epochs * batches) of the schedule, about 0.07% for task 1.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1.0 - step / total_steps)
    )

    last_path = state_dir / "last.pt" if settings.ckpt_dir else None

    # Per selection metric: the best validation score so far, the epoch that had
    # it and that epoch's validation metrics. The weights of every epoch some
    # metric prefers are in `state_dir/best_eNNN.pt`.
    best = {
        metric: {"score": -1.0, "epoch": 0, "val": None}
        for metric in settings.selections
    }
    start_epoch = 1
    history: list[dict] = []
    if last_path is not None and last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != settings.fingerprint():
            raise ValueError(
                f"{last_path} was written under {saved['fingerprint']}, "
                f"this run is {settings.fingerprint()}; refusing to resume"
            )
        load_trainable(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        _set_rng_state(saved["rng"])
        start_epoch = saved["epoch"] + 1
        for metric, track in saved["best"].items():
            best[metric] = {
                "score": track["score"],
                "epoch": track["epoch"],
                "val": Metrics(**track["val"]) if track["val"] else None,
            }
            if track["epoch"] and not _best_path(state_dir, track["epoch"]).exists():
                raise FileNotFoundError(
                    f"{last_path} says epoch {track['epoch']} is best on {metric}, "
                    f"but {_best_path(state_dir, track['epoch'])} is missing"
                )
        history = saved["history"]
        log(
            f"resumed after epoch {saved['epoch']} (best so far: "
            + ", ".join(f"{m} epoch {t['epoch']}" for m, t in best.items())
            + ")"
        )

    started = time.time()
    for epoch in range(start_epoch, settings.epochs + 1):
        epoch_started = time.time()
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(settings.seed * 100_003 + epoch)
        model.train()
        running, seen = 0.0, 0
        for step, batch in enumerate(train_loader, start=1):
            batch = _to_device(batch, device)
            optimizer.zero_grad()
            outputs = model(
                batch["pixel_values"], batch["input_ids"], batch["attention_mask"]
            )
            loss = loss_fn(outputs, batch["labels"])
            loss.backward()
            optimizer.step()
            if settings.scheduler_step == "batch":
                scheduler.step()
            size = len(batch["labels"])
            running += loss.item() * size
            seen += size
            if settings.log_every and step % settings.log_every == 0:
                per_step = (time.time() - epoch_started) / step
                log(
                    f"  epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss {running / seen:.4f} ({per_step:.2f}s/step)"
                )
        if settings.scheduler_step == "epoch":
            scheduler.step()

        val, _, _, val_loss = evaluate(model, val_loader, settings, device, loss_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / seen,
                "val_loss": val_loss,
                "val_accuracy": val.accuracy,
                "val_macro_f1": val.macro_f1,
                "val_weighted_f1": val.weighted_f1,
                "seconds": time.time() - epoch_started,
            }
        )
        improved = []
        for metric, track in best.items():
            score = getattr(val, metric)
            if score > track["score"]:  # strictly: the earliest best epoch wins
                track.update(score=score, epoch=epoch, val=val)
                improved.append(metric)
        if improved:
            _save(_best_path(state_dir, epoch), trainable_state(model))
        wanted = {track["epoch"] for track in best.values()}
        for path in state_dir.glob("best_e*.pt"):
            if int(path.stem.removeprefix("best_e")) not in wanted:
                path.unlink()
        log(
            f"epoch {epoch}/{settings.epochs} train loss {running / seen:.4f} | "
            f"val {val} | "
            f"{'best on ' + ', '.join(improved) + ' | ' if improved else ''}"
            f"{time.time() - epoch_started:.0f}s"
        )
        if last_path is not None:
            _save(
                last_path,
                {
                    "fingerprint": settings.fingerprint(),
                    "epoch": epoch,
                    "model": trainable_state(model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": _rng_state(),
                    "best": {
                        metric: {
                            "score": track["score"],
                            "epoch": track["epoch"],
                            "val": track["val"].as_dict() if track["val"] else None,
                        }
                        for metric, track in best.items()
                    },
                    "history": history,
                },
            )

    if any(track["epoch"] == 0 for track in best.values()):
        raise RuntimeError("no epoch was run, so there is no checkpoint to test")

    # The test split, once per distinct selected epoch, only now.
    tested: dict[int, tuple] = {}

    def test_at(epoch: int) -> tuple:
        if epoch not in tested:
            load_trainable(
                model,
                torch.load(
                    _best_path(state_dir, epoch), map_location="cpu", weights_only=True
                ),
            )
            metrics, labels, probabilities, _ = evaluate(
                model, test_loader, settings, device, loss_fn
            )
            tested[epoch] = (metrics, labels, probabilities)
        return tested[epoch]

    results = {}
    for metric, track in best.items():
        test, labels, probabilities = test_at(track["epoch"])
        results[metric] = (track, test, labels, probabilities)
        log(
            f"selected epoch {track['epoch']} on val {metric}={track['score']:.4f}"
            f" -> test {test}"
        )
    log(f"{len(tested)} test evaluation(s), {time.time() - started:.0f}s this session")

    if settings.ckpt_dir:
        last_path.unlink(missing_ok=True)
        for path in state_dir.glob("best_e*.pt"):
            path.unlink()

    primary, test, labels, probabilities = results[settings.select]
    secondary = {
        metric: {
            "best_epoch": track["epoch"],
            "val": track["val"],
            "test": metrics,
            "probabilities": probs,
        }
        for metric, (track, metrics, _, probs) in results.items()
        if metric != settings.select
    }
    return {
        "metrics": {"val": primary["val"], "test": test},
        "best_epoch": primary["epoch"],
        "history": history,
        "predictions": {
            "uids": np.array(test_uids),
            "labels": labels,
            "probabilities": probabilities,
        },
        "secondary": secondary,
    }
