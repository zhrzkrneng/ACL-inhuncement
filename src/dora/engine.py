"""Training loop for DORA: select on validation, touch test once.

Imports torch only. The encoders live in `src/dora/encoders.py` and are built by
the script, so this module runs in CI against tiny stand-in encoders.

Three things here are deliberate:

* The test split is evaluated once, after the loop, with the checkpoint that
  scored best on validation. Nothing in the loop reads it.
* The shuffle order of epoch e depends only on (seed, e), and the run can write
  a checkpoint every epoch, so a run that is killed (a Kaggle session ends, a
  container restarts) resumes into the order and the dropout stream an
  uninterrupted run would have had.
* A checkpoint records what produced it, and resuming under different settings
  is refused instead of silently continued.
"""

from __future__ import annotations

import os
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
    scheduler_step: str = "epoch"
    seed: int = 0
    log_every: int = 200
    ckpt_dir: Path | None = None

    def __post_init__(self):
        if self.select not in SELECT_METRICS:
            raise ValueError(f"select {self.select!r}, want one of {SELECT_METRICS}")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer {self.optimizer!r}, want one of {OPTIMIZERS}")
        if self.scheduler_step not in SCHEDULER_STEPS:
            raise ValueError(
                f"scheduler_step {self.scheduler_step!r}, want one of {SCHEDULER_STEPS}"
            )

    def fingerprint(self) -> dict:
        return {
            "task": self.task,
            "epochs": self.epochs,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "select": self.select,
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
    """Train, select on validation, evaluate test once. Returns a payload shaped
    like `src.train`'s, plus the per-epoch history."""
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

    ckpt = Path(settings.ckpt_dir) if settings.ckpt_dir else None
    last_path = ckpt / "last.pt" if ckpt else None
    best_path = ckpt / "best.pt" if ckpt else None
    if ckpt is not None:
        ckpt.mkdir(parents=True, exist_ok=True)

    start_epoch, best_score, best_epoch, best_val, best_state = 1, -1.0, 0, None, None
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
        best_score, best_epoch = saved["best_score"], saved["best_epoch"]
        best_val = Metrics(**saved["best_val"]) if saved["best_val"] else None
        history = saved["history"]
        if best_epoch:
            best_state = torch.load(best_path, map_location="cpu", weights_only=True)
        log(f"resumed after epoch {saved['epoch']} (best so far: epoch {best_epoch})")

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
        score = getattr(val, settings.select)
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
        improved = score > best_score  # strictly: the earliest best epoch wins
        if improved:
            best_score, best_epoch, best_val = score, epoch, val
            best_state = trainable_state(model)
            if best_path is not None:
                _save(best_path, best_state)
        log(
            f"epoch {epoch}/{settings.epochs} train loss {running / seen:.4f} | "
            f"val {val} | {'best ' if improved else ''}"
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
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "best_val": best_val.as_dict() if best_val else None,
                    "history": history,
                },
            )

    if best_state is None:
        raise RuntimeError("no epoch was run, so there is no checkpoint to test")
    load_trainable(model, best_state)
    test, labels, probabilities, _ = evaluate(
        model, test_loader, settings, device, loss_fn
    )
    log(f"selected epoch {best_epoch} on val {settings.select}={best_score:.4f}")
    log(f"test {test}  ({time.time() - started:.0f}s this session)")

    if ckpt is not None:
        for path in (last_path, best_path):
            path.unlink(missing_ok=True)
    return {
        "metrics": {"val": best_val, "test": test},
        "best_epoch": best_epoch,
        "history": history,
        "predictions": {
            "uids": np.array(test_uids),
            "labels": labels,
            "probabilities": probabilities,
        },
    }
