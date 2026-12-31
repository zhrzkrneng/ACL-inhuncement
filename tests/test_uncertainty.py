import json

import numpy as np
import pytest

from scripts import uncertainty


def _cell(directory, seeds=(0, 1, 2), n=60, k=3):
    rng = np.random.default_rng(0)
    labels = rng.integers(0, k, n)
    names = [f"c{i}" for i in range(k)]
    for seed in seeds:
        probs = rng.random((n, k))
        (directory / f"seed{seed}.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "test": {
                        "macro_f1": 0.30 + 0.01 * seed,
                        "weighted_f1": 0.50 + 0.02 * seed,
                        "per_class_f1": {c: 0.3 for c in names},
                        "support": {
                            c: int((labels == i).sum()) for i, c in enumerate(names)
                        },
                    },
                }
            )
        )
        np.savez(
            directory / f"seed{seed}.preds.npz",
            uids=np.arange(n),
            labels=labels,
            probabilities=probs,
        )


def _run(monkeypatch, capsys, *argv):
    monkeypatch.setattr("sys.argv", ["uncertainty", *argv])
    uncertainty.main()
    return capsys.readouterr().out


def test_the_metric_option_changes_what_is_averaged(tmp_path, monkeypatch, capsys):
    _cell(tmp_path)
    macro = _run(monkeypatch, capsys, str(tmp_path), "--n-boot", "20")
    weighted = _run(
        monkeypatch, capsys, str(tmp_path), "--n-boot", "20", "--metric", "weighted_f1"
    )
    assert "macro F1 over seeds" in macro and "31.00" in macro
    assert "weighted F1 over seeds" in weighted and "52.00" in weighted


def test_the_seeds_option_restricts_the_cell(tmp_path, monkeypatch, capsys):
    _cell(tmp_path)
    out = _run(
        monkeypatch, capsys, str(tmp_path), "--n-boot", "20", "--seeds", "0", "1"
    )
    assert "2 seeds" in out and "30.50" in out


def test_a_seed_that_is_not_in_the_cell_is_refused_not_ignored(tmp_path, monkeypatch):
    _cell(tmp_path)
    monkeypatch.setattr("sys.argv", ["uncertainty", str(tmp_path), "--seeds", "0", "9"])
    with pytest.raises(SystemExit, match="seeds \\[9\\]"):
        uncertainty.main()
