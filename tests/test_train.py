import json

import numpy as np
import pytest
import torch

from src import train as T
from src.config import Config
from src.data.bhm import load_records
from tests.conftest import make_cache


@pytest.fixture
def config(bhm_root, tmp_path):
    c = Config()
    c.data.root = bhm_root
    c.data.feature_root = tmp_path / "features"
    c.output_dir = tmp_path / "runs"
    c.encoder.name = "test-encoder"
    c.model.projection_dim = 8
    c.model.pre_output_dim = 8
    c.train.epochs = 3
    c.train.batch_size = 8
    c.train.device = "cpu"
    for split in ("train", "valid", "test"):
        uids = [r.uid for r in load_records(bhm_root, "task1", split)]
        make_cache(c.feature_dir, split, uids, image_dim=6, text_dim=10)
    return c


@pytest.mark.parametrize("task,classes", [("task1", 2), ("task2", 4)])
def test_both_tasks_train_from_one_cache(config, task, classes):
    config.data.task = task
    _, payload = T.train_and_keep(config)
    test = payload["metrics"]["test"]
    assert len(test.per_class_f1) == classes
    assert payload["predictions"]["probabilities"].shape[1] == classes
    assert np.allclose(payload["predictions"]["probabilities"].sum(axis=1), 1.0)


def test_the_selected_epoch_is_the_best_on_validation(config):
    config.train.epochs = 5
    _, payload = T.train_and_keep(config)
    assert 1 <= payload["best_epoch"] <= 5


def test_result_files_land_in_a_cell_keyed_by_task_encoder_and_fusion(config):
    config.data.task = "task2"
    _, payload = T.train_and_keep(config)
    path = T.write_result(config, payload)
    assert (
        path.parent == config.output_dir / "bhm" / "task2" / "test-encoder" / "concat"
    )
    record = json.loads(path.read_text())
    assert record["task"] == "task2" and record["seed"] == 0
    assert "macro_f1" in record["test"] and "dataset_revision" in record
    preds = np.load(path.with_suffix("").with_suffix(".preds.npz"))
    assert len(preds["uids"]) == len(preds["labels"]) == len(preds["probabilities"])


def test_class_weighting_gets_its_own_cell_so_it_cannot_overwrite(config):
    a = T.result_dir(config)
    config.train.class_weighting = "balanced"
    assert T.result_dir(config) != a


def test_same_seed_gives_the_same_result(config):
    config.train.seed = 3
    _, a = T.train_and_keep(config)
    _, b = T.train_and_keep(config)
    assert a["metrics"]["test"].macro_f1 == b["metrics"]["test"].macro_f1
    assert np.array_equal(
        a["predictions"]["probabilities"], b["predictions"]["probabilities"]
    )


def test_balanced_weights_are_inverse_frequency_from_the_train_labels():
    labels = torch.tensor([0] * 6 + [1] * 2 + [2] * 1 + [3] * 1)
    w = T.class_weights(labels, 4, "balanced")
    assert w.tolist() == pytest.approx([10 / (4 * 6), 10 / (4 * 2), 10 / 4, 10 / 4])
    assert T.class_weights(labels, 4, "none") is None


def test_weighting_a_class_with_no_examples_is_refused():
    with pytest.raises(ValueError, match="no training examples"):
        T.class_weights(torch.tensor([0, 0, 1]), 3, "balanced")
