import pytest

from src.data.entities import (
    append_rows,
    coverage,
    done_uids,
    keep_detections,
    keep_names,
    read_rows,
)


def test_keep_detections_filters_and_sorts():
    kept = keep_detections(["a", "b", "c"], [0.5, 0.9, 0.7], threshold=0.7)
    assert [d["label"] for d in kept] == ["b", "c"]  # 0.7 is kept: >=, not >


def test_keep_detections_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        keep_detections(["a"], [0.5, 0.6], 0.1)


def test_keep_names_slices_the_caption_not_the_tokenizer_word():
    caption = "x \u09a2\u09be\u0995\u09be\u09df y"
    spans = [
        {
            "entity_group": "LOC",
            "word": "damaged",
            "score": 0.9,
            "start": 2,
            "end": len(caption) - 2,
        }
    ]
    kept = keep_names(spans, caption, threshold=0.5)
    assert kept == [{"text": caption[2:-2], "type": "LOC", "score": 0.9}]


def test_keep_names_drops_unknown_types_low_scores_and_empty_text():
    caption = "abc def ghi"
    spans = [
        {"entity_group": "MISC", "word": "", "score": 0.99, "start": 0, "end": 3},
        {"entity_group": "LOC", "word": "", "score": 0.2, "start": 0, "end": 3},
        {"entity_group": "ORG", "word": "", "score": 0.99, "start": 3, "end": 4},
        {"entity_group": "per", "word": "", "score": 0.9, "start": 4, "end": 7},
    ]
    kept = keep_names(spans, caption, threshold=0.5)
    assert [(k["type"], k["text"]) for k in kept] == [("PER", "def")]


def test_rows_round_trip_and_append(tmp_path):
    append_rows(tmp_path, "train", "objects", [{"uid": "a", "items": []}])
    append_rows(tmp_path, "train", "objects", [{"uid": "b", "items": []}])
    assert done_uids(tmp_path, "train", "objects") == {"a", "b"}
    assert [r["uid"] for r in read_rows(tmp_path, "train", "objects")] == ["a", "b"]
    assert read_rows(tmp_path, "valid", "objects") == []


def test_kinds_are_kept_in_separate_files(tmp_path):
    append_rows(tmp_path, "train", "objects", [{"uid": "a", "items": []}])
    assert read_rows(tmp_path, "train", "names") == []


def test_unknown_kind_is_refused(tmp_path):
    with pytest.raises(ValueError):
        read_rows(tmp_path, "train", "faces")


def test_non_ascii_text_survives(tmp_path):
    name = "\u09ac\u09be\u0982\u09b2\u09be"
    append_rows(tmp_path, "t", "names", [{"uid": "a", "items": [{"text": name}]}])
    assert read_rows(tmp_path, "t", "names")[0]["items"][0]["text"] == name


def test_coverage_counts_memes_not_entities():
    rows = [
        {"items": [1, 2, 3]},
        {"items": []},
        {"items": [1]},
        {"items": []},
    ]
    c = coverage(rows)
    assert c["with_any"] == 2 and c["fraction"] == 0.5
    assert c["mean_per_meme"] == 1.0


def test_coverage_of_nothing():
    assert coverage([])["fraction"] == 0.0


def test_a_word_cut_into_pieces_comes_back_whole_and_once():
    caption = "ab cdefg hi"
    # three fragments inside "cdefg", as the tokenizer's offsets produce them
    spans = [
        {"entity_group": "PER", "score": 0.9, "start": 3, "end": 4},
        {"entity_group": "PER", "score": 0.8, "start": 4, "end": 5},
        {"entity_group": "PER", "score": 0.95, "start": 5, "end": 8},
    ]
    kept = keep_names(spans, caption, threshold=0.5)
    assert [(k["text"], k["score"]) for k in kept] == [("cdefg", 0.8)]


def test_spans_of_different_types_are_not_merged():
    caption = "abc def"
    spans = [
        {"entity_group": "PER", "score": 0.9, "start": 0, "end": 3},
        {"entity_group": "LOC", "score": 0.9, "start": 0, "end": 3},
    ]
    assert len(keep_names(spans, caption, threshold=0.5)) == 2


def test_one_character_words_are_dropped():
    caption = "a bc"
    spans = [{"entity_group": "PER", "score": 0.9, "start": 0, "end": 1}]
    assert keep_names(spans, caption, threshold=0.5) == []
