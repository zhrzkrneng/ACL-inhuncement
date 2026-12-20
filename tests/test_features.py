import pytest
import torch

from src.data import features as F
from tests.conftest import make_cache

UIDS = [f"m{i}.jpg" for i in range(10)]


def labels_for(uids, value=1):
    return {u: value for u in uids}


def test_roundtrip_records_what_produced_the_cache(tmp_path):
    make_cache(tmp_path, "train", UIDS, encoder="enc-a")
    meta = F.FeatureCache(tmp_path, "train").load()["meta"]
    assert meta["encoder"] == "enc-a"
    assert (meta["count"], meta["image_dim"], meta["text_dim"]) == (10, 6, 4)
    assert "torch" in meta["versions"]


def test_dataset_reports_each_towers_own_width(tmp_path):
    make_cache(tmp_path, "train", UIDS, image_dim=512, text_dim=1024)
    ds = F.FeatureDataset(tmp_path, "train", labels_for(UIDS))
    assert (ds.image_dim, ds.text_dim) == (512, 1024)


def test_a_task_that_labels_a_subset_reads_only_those_memes(tmp_path):
    """Task 2 labels the hateful subset; it must reuse task 1's cache, in order."""
    make_cache(tmp_path, "train", UIDS)
    subset = {UIDS[i]: i % 4 for i in (1, 4, 7)}
    ds = F.FeatureDataset(tmp_path, "train", subset)
    assert ds.uids == [UIDS[1], UIDS[4], UIDS[7]]
    assert ds.labels.tolist() == [1, 0, 3]
    full = F.FeatureCache(tmp_path, "train").load()["image_features"]
    assert torch.equal(ds.image_features, full[[1, 4, 7]])


def test_a_label_for_a_meme_the_cache_lacks_is_an_error(tmp_path):
    make_cache(tmp_path, "train", UIDS[:8])
    with pytest.raises(ValueError, match="no features for 2 labelled"):
        F.FeatureDataset(tmp_path, "train", labels_for(UIDS))


def test_a_cache_from_another_encoder_is_refused(tmp_path):
    make_cache(tmp_path, "train", UIDS, encoder="enc-a")
    with pytest.raises(F.CacheMismatch, match="enc-a"):
        F.FeatureDataset(tmp_path, "train", labels_for(UIDS), expect_encoder="enc-b")


def test_a_cache_across_a_transformers_major_version_is_refused(tmp_path, monkeypatch):
    make_cache(tmp_path, "train", UIDS)
    payload = F.FeatureCache(tmp_path, "train").load()
    payload["meta"]["versions"]["transformers"] = "4.57.6"
    torch.save(payload, tmp_path / "train.pt")
    monkeypatch.setattr(F, "_versions", lambda: {"transformers": "5.22.0"})
    with pytest.raises(F.CacheMismatch, match="4.x.*5.x"):
        F.FeatureDataset(tmp_path, "train", labels_for(UIDS))


def test_save_refuses_counts_that_disagree(tmp_path):
    with pytest.raises(ValueError, match="counts disagree"):
        F.FeatureCache(tmp_path, "t").save(
            torch.zeros(3, 2), torch.zeros(2, 2), ["a", "b", "c"], "e"
        )


def test_missing_cache_names_the_script_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="extract_features"):
        F.FeatureDataset(tmp_path, "train", {"a": 0})


def shard(tmp_path, start, n, encoder="e"):
    F.save_shard(
        tmp_path, "train", start, torch.zeros(n, 2), torch.zeros(n, 2), encoder
    )


def test_shards_that_tile_from_zero_load_in_order(tmp_path):
    shard(tmp_path, 4, 4)
    shard(tmp_path, 0, 4)
    assert [s["start"] for s in F.load_shards(tmp_path, "train", "e")] == [0, 4]


def test_a_gap_between_shards_is_refused(tmp_path):
    shard(tmp_path, 0, 4)
    shard(tmp_path, 8, 4)
    with pytest.raises(F.ShardError, match="do not tile"):
        F.load_shards(tmp_path, "train", "e")


def test_shards_from_another_encoder_are_refused(tmp_path):
    shard(tmp_path, 0, 4, encoder="other")
    with pytest.raises(F.ShardError, match="not 'e'"):
        F.load_shards(tmp_path, "train", "e")


def test_clear_shards_reports_how_many_it_removed(tmp_path):
    shard(tmp_path, 0, 2)
    shard(tmp_path, 2, 2)
    assert F.clear_shards(tmp_path, "train") == 2
    assert F.load_shards(tmp_path, "train", "e") == []
