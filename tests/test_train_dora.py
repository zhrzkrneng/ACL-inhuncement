"""scripts/train_dora.py end to end, with stand-in encoders in place of a download."""

import json

import numpy as np
import pytest

from scripts import train_dora
from scripts._cells import load_cell, load_predictions
from src.data.bhm import Record
from tests.dora_helpers import FakeTokenizer, TinyImage, TinyText


@pytest.fixture
def stand_in_encoders(monkeypatch):
    # The head's default widths are 512 and 1024, so the stand-ins match them.
    monkeypatch.setattr(
        train_dora,
        "build_encoders",
        lambda: (TinyImage(512), TinyText(1024), FakeTokenizer()),
    )


def args(root, tmp_path, *extra, task="task1"):
    out = str(tmp_path / "runs")
    return [
        *("--task", task, "--data-root", str(root), "--output-dir", out),
        *("--epochs", "2", "--optimizer", "adamw", "--lr", "1e-2"),
        *("--num-workers", "0", "--device", "cpu"),
        *extra,
    ]


def cell(root, tmp_path, *extra, task="task1"):
    parsed = train_dora.parse(args(root, tmp_path, *extra, task=task))
    return train_dora.result_dir(parsed)


def test_a_smoke_run_writes_under_smoke_and_is_flagged(
    bhm_root, tmp_path, stand_in_encoders, capsys
):
    path = train_dora.main(args(bhm_root, tmp_path, "--limit", "8"))
    assert path == cell(bhm_root, tmp_path, "--limit", "8") / "seed0.json"
    assert "runs/smoke/task1/dora/released+" in str(path)
    assert "SMOKE RUN" in capsys.readouterr().out
    result = json.loads(path.read_text())
    assert result["smoke"] is True and result["encoder"] == "dora"


def test_the_result_is_readable_by_the_existing_summary_tools(
    bhm_root, tmp_path, stand_in_encoders
):
    train_dora.main(args(bhm_root, tmp_path, "--seed", "0"))
    train_dora.main(args(bhm_root, tmp_path, "--seed", "1"))
    folder = cell(bhm_root, tmp_path)
    assert "runs/bhm/task1/dora/released+" in str(folder)
    runs = load_cell(folder)
    assert [r["seed"] for r in runs] == [0, 1]
    for key in ("task", "best_epoch", "val", "test", "dataset_revision", "history"):
        assert key in runs[0]
    assert runs[0]["settings"]["scheduler_step"] == "epoch"  # the released behaviour
    uids, labels, predictions, probabilities = load_predictions(folder, [0, 1])
    assert probabilities.shape == (2, 12, 2) and len(uids) == len(labels) == 12


def test_a_finished_seed_is_skipped_not_overwritten(
    bhm_root, tmp_path, stand_in_encoders, capsys
):
    first = train_dora.main(args(bhm_root, tmp_path))
    before = first.read_text()
    assert train_dora.main(args(bhm_root, tmp_path)) is None
    assert "skipping" in capsys.readouterr().out
    assert first.read_text() == before
    assert train_dora.main(args(bhm_root, tmp_path, "--force")) == first


def test_task2_uses_class_weights_and_four_outputs(
    bhm_root, tmp_path, stand_in_encoders
):
    path = train_dora.main(args(bhm_root, tmp_path, task="task2"))
    result = json.loads(path.read_text())
    assert result["class_weighting"] == "balanced"
    assert set(result["test"]["per_class_f1"]) == {"TI", "TO", "TC", "TS"}
    assert np.load(path.with_suffix(".preds.npz"))["probabilities"].shape[1] == 4


def test_a_caption_length_other_than_fifty_is_refused(
    bhm_root, tmp_path, stand_in_encoders
):
    with pytest.raises(SystemExit):
        train_dora.main(args(bhm_root, tmp_path, "--max-len", "64"))


def test_the_smoke_subset_keeps_every_class():
    records = [Record(f"{i}", "c", 0) for i in range(20)]
    records += [Record(f"r{i}", "c", 3) for i in range(2)]
    chosen = train_dora.smoke_subset(records, 6, 4)
    assert len(chosen) == 6 and {r.label for r in chosen} == {0, 3}
    assert (
        train_dora.smoke_subset(records, 100, 4)
        == [r for pair in zip(records[:2], records[20:], strict=True) for r in pair]
        + records[2:20]
    )


def test_the_released_script_defaults_are_the_papers():
    parsed = train_dora.parse(["--task", "task1"])
    assert (parsed.epochs, parsed.batch_size, parsed.lr, parsed.heads) == (
        20, 4, 2e-5, 2,
    )  # fmt: skip
    assert (parsed.optimizer, parsed.normalisation) == ("madgrad", "imagenet")
    assert parsed.device == "auto"  # a GPU is used when there is one


def test_the_default_run_has_the_plain_cell_name():
    parsed = train_dora.parse(["--task", "task1"])
    assert train_dora.cell_name(parsed) == "released"


def test_any_changed_setting_gets_its_own_cell():
    short = train_dora.parse(["--task", "task1", "--epochs", "1"])
    other_lr = train_dora.parse(["--task", "task1", "--lr", "1e-3", "--epochs", "1"])
    assert train_dora.cell_name(short) == "released+epochs=1"
    assert train_dora.cell_name(other_lr) == "released+epochs=1+lr=0.001"
    # not a setting that changes the number: where it runs and how it is logged
    same = train_dora.parse(["--task", "task1", "--device", "cpu", "--log-every", "1"])
    assert train_dora.cell_name(same) == "released"


def test_print_cell_prints_the_folder_and_trains_nothing(capsys):
    assert train_dora.main(["--task", "task2", "--epochs", "5", "--print-cell"]) is None
    assert capsys.readouterr().out.strip() == "runs/bhm/task2/dora/released+epochs=5"
