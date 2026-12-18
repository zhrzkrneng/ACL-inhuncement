import csv

import pytest

from src.data import bhm


def test_records_carry_the_fixed_class_index(bhm_root):
    records = bhm.load_records(bhm_root, "task1", "train")
    assert {r.label for r in records} == {0, 1}
    hate = bhm.TASKS["task1"].index("hate")
    assert all(
        (r.label == hate) == (int(r.uid.split("_")[1].split(".")[0]) % 2 == 0)
        for r in records
    )


def test_caption_whitespace_is_collapsed(bhm_root):
    assert bhm.load_records(bhm_root, "task1", "train")[0].caption == "caption 0"


def test_unknown_label_is_refused_with_its_line(bhm_root):
    path = bhm.csv_path(bhm_root, "task1", "train")
    rows = list(csv.reader(path.open(encoding="utf-8")))
    rows[3][2] = "maybe"
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)
    with pytest.raises(ValueError, match=r"train-task1.csv:4.*'maybe'"):
        bhm.load_records(bhm_root, "task1", "train")


def test_duplicate_image_is_refused(bhm_root):
    path = bhm.csv_path(bhm_root, "task1", "test")
    rows = list(csv.reader(path.open(encoding="utf-8")))
    rows.append(rows[1])
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)
    with pytest.raises(ValueError, match="duplicate image"):
        bhm.load_records(bhm_root, "task1", "test")


def test_missing_csv_names_the_script_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_bhm"):
        bhm.load_records(tmp_path, "task1", "train")


def test_unknown_task_and_split_are_refused(bhm_root):
    with pytest.raises(ValueError, match="unknown task"):
        bhm.load_records(bhm_root, "task3", "train")
    with pytest.raises(ValueError, match="unknown split"):
        bhm.load_records(bhm_root, "task1", "dev")


def test_missing_images_counts_files_not_rows(bhm_root):
    assert all(not v for v in bhm.missing_images(bhm_root).values())
    (bhm_root / "Memes" / "test_3.jpg").unlink()
    absent = bhm.missing_images(bhm_root)
    assert absent["test"] == ["test_3.jpg"] and not absent["train"]


def test_task2_is_the_hateful_subset(bhm_root):
    assert all(bhm.task2_is_hate_subset(bhm_root).values())


def test_a_task2_meme_that_is_not_hateful_in_task1_is_caught(bhm_root):
    path = bhm.csv_path(bhm_root, "task2", "test")
    rows = list(csv.reader(path.open(encoding="utf-8")))
    rows.append(["test_1.jpg", "x", "TI"])  # test_1 is non-hate in task 1
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)
    assert bhm.task2_is_hate_subset(bhm_root)["test"] is False
