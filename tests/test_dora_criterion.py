"""The reproduction criterion: mean +/- 2 sd of the seeds must contain the paper."""

import json
import sys

import numpy as np
import pytest

from scripts import dora_criterion


def test_inside_two_sd_is_consistent_and_outside_is_not():
    values = np.array([68.0, 70.0, 72.0, 74.0, 66.0])  # mean 70, sd 3.16
    assert dora_criterion.verdict(values, 72.0)["label"] == "consistent"
    assert dora_criterion.verdict(values, 79.0)["label"] == "not reproduced"
    assert dora_criterion.verdict(values, 62.0)["label"] == "not reproduced"


def test_the_sample_sd_is_used_not_the_population_sd():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert dora_criterion.verdict(values, 3.0)["sd"] == pytest.approx(np.sqrt(2.5))


def test_the_interval_is_exactly_two_sd_wide_on_each_side():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    found = dora_criterion.verdict(values, 3.0)
    assert found["high"] - 3.0 == pytest.approx(2 * found["sd"])
    # a paper value just past the raw edge is outside, however it would round
    assert dora_criterion.verdict(values, found["high"] + 1e-6)["label"] == (
        "not reproduced"
    )
    assert dora_criterion.verdict(values, found["high"] - 1e-6)["label"] == (
        "consistent"
    )


def test_fewer_than_five_seeds_is_only_ever_provisional():
    found = dora_criterion.verdict(np.array([70.0, 71.0, 72.0]), 71.0)
    assert found["label"].startswith("provisional: consistent (3 of 5 seeds)")


def test_one_seed_has_no_verdict():
    assert "undefined" in dora_criterion.verdict(np.array([70.0]), 72.0)["label"]


def write_cell(folder, weighted, macro, others=None):
    folder.mkdir(parents=True)
    for seed, (w, m) in enumerate(zip(weighted, macro, strict=True)):
        run = {
            "seed": seed,
            "task": "task2",
            "select_metric": "accuracy",
            "best_epoch": 1,
            "test": {"weighted_f1": w / 100, "macro_f1": m / 100},
        }
        if others:
            run["secondary_selection"] = {
                name: {
                    "best_epoch": 5,
                    "test": {"weighted_f1": (w + 3) / 100, "macro_f1": (m + 20) / 100},
                }
                for name in others
            }
        (folder / f"seed{seed}.json").write_text(json.dumps(run))


def test_the_script_judges_each_selection_and_reports_both_gaps(
    tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "released"
    write_cell(
        folder,
        weighted=[60, 61, 62, 63, 64],
        macro=[20, 21, 22, 23, 24],
        others=["weighted_f1"],
    )
    monkeypatch.setattr(sys, "argv", ["dora_criterion", str(folder)])
    dora_criterion.main()
    out = capsys.readouterr().out
    assert "selected on val accuracy (primary)" in out
    assert "selected on val weighted_f1 (secondary)" in out
    # primary: weighted mean 62 against the paper's 72.0, far outside two sd
    assert "verdict: not reproduced" in out
    assert "gap to the paper, weighted F1: -10.00" in out
    # macro gap is against the paper's 45: mean 22 -> -23.00; secondary 42 -> -3.00
    assert "gap to the paper: -23.00" in out and "gap to the paper: -3.00" in out
    assert "provisional" not in out  # five seeds


def test_a_cell_with_a_seed_lacking_the_other_selections_reports_only_the_primary(
    tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "released"
    write_cell(folder, [70, 71, 72, 73, 74], [40, 41, 42, 43, 44], others=["macro_f1"])
    old = json.loads((folder / "seed0.json").read_text())
    del old["secondary_selection"]
    (folder / "seed0.json").write_text(json.dumps(old))
    monkeypatch.setattr(sys, "argv", ["dora_criterion", str(folder)])
    dora_criterion.main()
    out = capsys.readouterr().out
    assert "(primary)" in out and "(secondary)" not in out
