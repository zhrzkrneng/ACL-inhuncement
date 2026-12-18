"""The training loop: selection, the test split, resuming. All on synthetic data."""

import numpy as np
import pytest
import torch

import src.dora.engine as engine
from src.data.bhm import class_names
from src.dora.engine import Settings, fit
from src.dora.model import balanced_class_weights
from src.utils.metrics import Metrics
from src.utils.seed import set_seed
from tests.dora_helpers import loaders, tiny_model

CPU = torch.device("cpu")


def run(root, task="task1", epochs=3, seed=0, ckpt=None, optimizer="adamw", **extra):
    set_seed(seed)
    model = tiny_model(task, seed)
    train, val, test, uids, labels = loaders(root, task, seed=seed)
    settings = Settings(
        task=task,
        class_names=class_names(task),
        epochs=epochs,
        lr=extra.pop("lr", 1e-2),
        optimizer=optimizer,
        seed=seed,
        ckpt_dir=ckpt,
        log_every=0,
        **extra,
    )
    weights = balanced_class_weights(labels, 4) if task == "task2" else None
    payload = fit(
        model, train, val, test, settings, CPU, uids, weights, log=lambda *_: None
    )
    return payload, (train, val, test)


def scripted_metrics(score):
    return Metrics(
        accuracy=score, macro_f1=score, weighted_f1=score, auroc=float("nan")
    )


def test_payload_has_what_the_downstream_scripts_read(bhm_root):
    payload, (_, _, test) = run(bhm_root)
    assert set(payload) == {"metrics", "best_epoch", "history", "predictions"}
    assert 1 <= payload["best_epoch"] <= 3 and len(payload["history"]) == 3
    p = payload["predictions"]
    assert p["probabilities"].shape == (12, 2)
    assert np.allclose(p["probabilities"].sum(1), 1)
    assert list(p["uids"]) == [f"test_{i}.jpg" for i in range(12)]
    assert set(payload["metrics"]) == {"val", "test"}
    assert payload["metrics"]["test"].support == {"non-hate": 6, "hate": 6}


def test_task2_trains_with_class_weights(bhm_root):
    payload, _ = run(bhm_root, task="task2", epochs=2)
    probabilities = payload["predictions"]["probabilities"]
    assert probabilities.shape == (6, 4) and np.isfinite(probabilities).all()


def test_the_test_split_is_evaluated_once_and_only_after_every_epoch(
    bhm_root, monkeypatch
):
    seen = []
    real = engine.evaluate

    def spy(model, loader, settings, device, loss_fn):
        seen.append(loader)
        return real(model, loader, settings, device, loss_fn)

    monkeypatch.setattr(engine, "evaluate", spy)
    _, (_, val, test) = run(bhm_root, epochs=3)
    assert [loader is test for loader in seen] == [False, False, False, True]
    assert all(loader is val for loader in seen[:3])


def scripted(monkeypatch, scores):
    """Replace evaluation: validation returns `scores` in turn, test a fixed answer."""
    queue = list(scores)

    def fake(model, loader, settings, device, loss_fn):
        if loader.dataset.records[0].uid.startswith("test"):
            return scripted_metrics(0.5), np.zeros(12, int), np.full((12, 2), 0.5), 0.0
        score = queue.pop(0)
        return scripted_metrics(score), np.zeros(8, int), np.full((8, 2), 0.5), 0.0

    monkeypatch.setattr(engine, "evaluate", fake)


def test_the_earliest_of_equally_good_epochs_wins(bhm_root, monkeypatch):
    scripted(monkeypatch, [0.5, 0.7, 0.7, 0.6])
    payload, _ = run(bhm_root, epochs=4)
    assert payload["best_epoch"] == 2


def test_the_selection_metric_is_the_one_asked_for(bhm_root, monkeypatch):
    values = iter([(0.9, 0.1), (0.5, 0.2), (0.4, 0.3)])  # (accuracy, weighted F1)

    def fake(model, loader, settings, device, loss_fn):
        if loader.dataset.records[0].uid.startswith("test"):
            return scripted_metrics(0.5), np.zeros(12, int), np.full((12, 2), 0.5), 0.0
        accuracy, weighted = next(values)
        metrics = Metrics(accuracy, 0.0, weighted, float("nan"))
        return metrics, np.zeros(8, int), np.full((8, 2), 0.5), 0.0

    monkeypatch.setattr(engine, "evaluate", fake)
    payload, _ = run(bhm_root, epochs=3, select="weighted_f1")
    assert payload["best_epoch"] == 3  # accuracy would have said epoch 1


def test_invalid_settings_are_refused():
    for bad in ({"select": "auc"}, {"optimizer": "sgdd"}, {"scheduler_step": "step"}):
        with pytest.raises(ValueError):
            Settings(task="task1", class_names=("a", "b"), **bad)


class Crash(RuntimeError):
    pass


def crash_on_nth_validation(monkeypatch, n):
    real, count = engine.evaluate, {"n": 0}

    def flaky(model, loader, settings, device, loss_fn):
        if loader.dataset.records[0].uid.startswith("valid"):
            count["n"] += 1
            if count["n"] == n:
                raise Crash("the session ended")
        return real(model, loader, settings, device, loss_fn)

    monkeypatch.setattr(engine, "evaluate", flaky)
    return real


@pytest.mark.parametrize("optimizer", ["adamw", "sgd", "madgrad"])
def test_a_resumed_run_equals_an_uninterrupted_one(
    bhm_root, tmp_path, monkeypatch, optimizer
):
    if optimizer == "madgrad":
        pytest.importorskip("madgrad")
    whole, _ = run(bhm_root, epochs=4, optimizer=optimizer, lr=1e-2)

    real = crash_on_nth_validation(monkeypatch, 3)  # dies in epoch 3, after epoch 2
    with pytest.raises(Crash):
        run(bhm_root, epochs=4, optimizer=optimizer, lr=1e-2, ckpt=tmp_path / "ck")
    assert (tmp_path / "ck" / "last.pt").exists()
    monkeypatch.setattr(engine, "evaluate", real)

    resumed, _ = run(
        bhm_root, epochs=4, optimizer=optimizer, lr=1e-2, ckpt=tmp_path / "ck"
    )
    assert resumed["best_epoch"] == whole["best_epoch"]
    assert np.allclose(
        resumed["predictions"]["probabilities"],
        whole["predictions"]["probabilities"],
        atol=1e-6,
    )
    for a, b in zip(resumed["history"], whole["history"], strict=True):
        assert a["epoch"] == b["epoch"]
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-6)


def test_a_checkpoint_from_other_settings_is_not_resumed(
    bhm_root, tmp_path, monkeypatch
):
    real = crash_on_nth_validation(monkeypatch, 2)
    with pytest.raises(Crash):
        run(bhm_root, epochs=3, lr=1e-2, ckpt=tmp_path / "ck")
    monkeypatch.setattr(engine, "evaluate", real)
    with pytest.raises(ValueError, match="refusing to resume"):
        run(bhm_root, epochs=3, lr=5e-3, ckpt=tmp_path / "ck")


def test_checkpoints_are_deleted_once_the_run_has_finished(bhm_root, tmp_path):
    run(bhm_root, epochs=2, ckpt=tmp_path / "ck")
    assert list((tmp_path / "ck").iterdir()) == []


def test_a_killed_write_leaves_no_half_checkpoint(bhm_root, tmp_path, monkeypatch):
    """The checkpoint is written beside its name and renamed: if the write dies,
    the previous one is still there and still loads."""
    real_save, calls = torch.save, {"n": 0}

    def dying(obj, path, *args, **kwargs):
        calls["n"] += 1
        if str(path).endswith("last.pt.tmp") and calls["n"] > 3:
            raise Crash("killed mid-write")
        return real_save(obj, path, *args, **kwargs)

    monkeypatch.setattr(torch, "save", dying)
    with pytest.raises(Crash):
        run(bhm_root, epochs=3, ckpt=tmp_path / "ck")
    torch.load(tmp_path / "ck" / "last.pt", weights_only=True)  # still readable
