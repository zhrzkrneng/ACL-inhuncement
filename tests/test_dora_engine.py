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
    assert set(payload) == {
        "metrics",
        "best_epoch",
        "history",
        "predictions",
        "secondary",
    }
    assert payload["secondary"] == {}  # nothing extra unless asked for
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


# --- several selections from one training run --------------------------------
#
# The first real task-2 seed picked epoch 1 on validation accuracy: that epoch
# predicted the majority class for every meme, which scores 79.7% accuracy on
# validation and 0.22 macro F1, and no later epoch beat it on accuracy while
# several had macro F1 above 0.4. These tests script that shape.

COLLAPSE_THEN_LEARN = [
    # (accuracy, macro F1, weighted F1)
    (0.80, 0.22, 0.71),  # all one class: the highest accuracy
    (0.70, 0.40, 0.74),
    (0.75, 0.47, 0.78),  # the best weighted F1
    (0.74, 0.49, 0.76),  # the best macro F1
]


def fingerprint(model):
    return round(sum(p.sum().item() for p in model.parameters() if p.requires_grad), 6)


def scripted_selection(monkeypatch, scores):
    """Validation returns `scores` in turn. Test returns probabilities that all
    equal a fingerprint of the weights in the model at that moment, so a test can
    say which epoch's weights were being evaluated. Returns the log."""
    queue = list(scores)
    log = {"calls": [], "epoch_fingerprints": []}

    def fake(model, loader, settings, device, loss_fn):
        is_test = loader.dataset.records[0].uid.startswith("test")
        log["calls"].append("test" if is_test else "valid")
        if is_test:
            probabilities = np.full((12, 2), fingerprint(model))
            return scripted_metrics(0.5), np.zeros(12, int), probabilities, 0.0
        accuracy, macro, weighted = queue.pop(0)
        log["epoch_fingerprints"].append(fingerprint(model))
        metrics = Metrics(accuracy, macro, weighted, float("nan"))
        return metrics, np.zeros(8, int), np.full((8, 2), 0.5), 0.0

    monkeypatch.setattr(engine, "evaluate", fake)
    return log


def test_each_selection_gets_the_epoch_it_prefers(bhm_root, monkeypatch):
    scripted_selection(monkeypatch, COLLAPSE_THEN_LEARN)
    payload, _ = run(bhm_root, epochs=4, also_select=("weighted_f1", "macro_f1"))
    assert payload["best_epoch"] == 1  # the primary is still accuracy
    assert payload["secondary"]["weighted_f1"]["best_epoch"] == 3
    assert payload["secondary"]["macro_f1"]["best_epoch"] == 4
    assert payload["secondary"]["macro_f1"]["val"].macro_f1 == 0.49


def test_each_selection_is_tested_with_its_own_epochs_weights(bhm_root, monkeypatch):
    log = scripted_selection(monkeypatch, COLLAPSE_THEN_LEARN)
    payload, _ = run(bhm_root, epochs=4, also_select=("weighted_f1", "macro_f1"))
    seen = log["epoch_fingerprints"]
    assert len(set(seen)) == 4  # the weights really differ between epochs
    primary = payload["predictions"]["probabilities"][0, 0]
    assert primary == pytest.approx(seen[0])
    weighted = payload["secondary"]["weighted_f1"]["probabilities"][0, 0]
    assert weighted == pytest.approx(seen[2])
    macro = payload["secondary"]["macro_f1"]["probabilities"][0, 0]
    assert macro == pytest.approx(seen[3])


def test_the_test_split_is_read_once_per_distinct_epoch_and_only_at_the_end(
    bhm_root, monkeypatch
):
    scores = [(0.8, 0.2, 0.7), (0.7, 0.4, 0.8), (0.6, 0.5, 0.8), (0.5, 0.3, 0.6)]
    log = scripted_selection(monkeypatch, scores)
    # accuracy -> epoch 1, weighted F1 -> epoch 2 (earliest of a tie), macro F1 -> 3
    run(bhm_root, epochs=4, also_select=("weighted_f1", "macro_f1"))
    assert log["calls"] == ["valid"] * 4 + ["test"] * 3


def test_two_selections_that_agree_share_one_test_evaluation(bhm_root, monkeypatch):
    scores = [(0.8, 0.2, 0.7), (0.7, 0.5, 0.8), (0.6, 0.4, 0.6)]
    log = scripted_selection(monkeypatch, scores)
    payload, _ = run(bhm_root, epochs=3, also_select=("weighted_f1", "macro_f1"))
    assert log["calls"] == ["valid"] * 3 + ["test"] * 2  # epochs 1 and 2
    assert payload["secondary"]["weighted_f1"]["best_epoch"] == 2
    assert payload["secondary"]["macro_f1"]["best_epoch"] == 2
    assert np.array_equal(
        payload["secondary"]["weighted_f1"]["probabilities"],
        payload["secondary"]["macro_f1"]["probabilities"],
    )


def test_the_primary_metric_is_not_repeated_among_the_others():
    settings = Settings(
        task="task1",
        class_names=("a", "b"),
        select="weighted_f1",
        also_select=("weighted_f1", "accuracy", "accuracy"),
    )
    assert settings.selections == ("weighted_f1", "accuracy")
    with pytest.raises(ValueError, match="also_select"):
        Settings(task="task1", class_names=("a", "b"), also_select=("auc",))


def test_best_weights_are_kept_on_disk_and_the_scratch_is_removed(
    bhm_root, monkeypatch, tmp_path
):
    import tempfile

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    log = scripted_selection(monkeypatch, COLLAPSE_THEN_LEARN)
    run(bhm_root, epochs=4, also_select=("weighted_f1", "macro_f1"))
    assert list(scratch.iterdir()) == []
    assert log["calls"].count("test") == 3


def test_a_resumed_run_with_several_selections_equals_an_uninterrupted_one(
    bhm_root, tmp_path, monkeypatch
):
    both = {"also_select": ("weighted_f1", "macro_f1")}
    whole, _ = run(bhm_root, epochs=4, lr=1e-2, **both)

    real = crash_on_nth_validation(monkeypatch, 3)  # dies in epoch 3
    with pytest.raises(Crash):
        run(bhm_root, epochs=4, lr=1e-2, ckpt=tmp_path / "ck", **both)
    monkeypatch.setattr(engine, "evaluate", real)
    resumed, _ = run(bhm_root, epochs=4, lr=1e-2, ckpt=tmp_path / "ck", **both)

    assert resumed["best_epoch"] == whole["best_epoch"]
    for metric in ("weighted_f1", "macro_f1"):
        a, b = resumed["secondary"][metric], whole["secondary"][metric]
        assert a["best_epoch"] == b["best_epoch"]
        assert np.allclose(a["probabilities"], b["probabilities"], atol=1e-6)
    assert list((tmp_path / "ck").iterdir()) == []


def test_a_checkpoint_made_for_other_selections_is_not_resumed(
    bhm_root, tmp_path, monkeypatch
):
    real = crash_on_nth_validation(monkeypatch, 2)
    with pytest.raises(Crash):
        run(bhm_root, epochs=3, ckpt=tmp_path / "ck", also_select=("macro_f1",))
    monkeypatch.setattr(engine, "evaluate", real)
    with pytest.raises(ValueError, match="refusing to resume"):
        run(bhm_root, epochs=3, ckpt=tmp_path / "ck", also_select=("weighted_f1",))
