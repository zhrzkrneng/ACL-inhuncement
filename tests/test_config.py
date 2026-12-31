import pytest

from src.config import Config, load_config, validate


def write(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    return path


def test_defaults_load_from_an_empty_file(tmp_path):
    config = load_config(write(tmp_path, ""))
    assert config.data.task == "task1"
    assert config.train.select_metric == "macro_f1"


def test_unknown_key_is_an_error_not_ignored(tmp_path):
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(write(tmp_path, "model:\n  fusoin: align\n"))


def test_unknown_section_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="unknown top-level"):
        load_config(write(tmp_path, "oops: 1\n"))


def test_split_encoder_needs_both_towers(tmp_path):
    text = "encoder:\n  kind: split\n  image_model: a\n"
    with pytest.raises(ValueError, match="needs image_model and text_model"):
        load_config(write(tmp_path, text))


def test_misspelt_choice_fails_before_any_encoding():
    config = Config()
    config.train.select_metric = "f1"
    with pytest.raises(ValueError, match="select_metric"):
        validate(config)


def test_feature_dir_is_not_keyed_by_task():
    """Both tasks must read one encoding, so the cache path cannot hold the task."""
    a, b = Config(), Config()
    a.data.task, b.data.task = "task1", "task2"
    assert a.feature_dir == b.feature_dir


def test_feature_dir_is_keyed_by_encoder():
    a, b = Config(), Config()
    b.encoder.name = "other/model"
    assert a.feature_dir != b.feature_dir


def test_shipped_configs_load():
    from pathlib import Path

    for path in sorted(Path("configs").glob("*.yaml")):
        load_config(path)
