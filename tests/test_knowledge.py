import numpy as np
import pytest
import torch

from src.config import Config, ModelConfig, validate
from src.data import knowledge as K
from src.data.entities import append_rows
from src.models import MemeClassifier
from src.train import cell_name


def items(*labels):
    return [{"label": label, "score": 0.9} for label in labels]


def test_vocabulary_is_the_80_coco_classes_once():
    assert len(K.COCO_CLASSES) == 80 == len(set(K.COCO_CLASSES))
    assert K.COCO_CLASSES[0] == "person"


def test_vector_counts_on_a_log_scale():
    v = K.vector(items("person", "person", "tie"), "objects")
    assert v.shape == (80,) and v.dtype == np.float32
    assert v[K.COCO_CLASSES.index("person")] == pytest.approx(np.log1p(2))
    assert v[K.COCO_CLASSES.index("tie")] == pytest.approx(np.log1p(1))
    assert np.count_nonzero(v) == 2


def test_person_and_nonperson_split_the_same_counts():
    det = items("person", "person", "person", "cat")
    person = K.vector(det, "person")
    rest = K.vector(det, "nonperson")
    assert person.shape == (1,) and rest.shape == (79,)
    assert person[0] == pytest.approx(np.log1p(3))
    assert rest.sum() == pytest.approx(np.log1p(1))  # the cat, and no person
    full = K.vector(det, "objects")
    assert full.sum() == pytest.approx(person.sum() + rest.sum())


def test_an_empty_meme_is_a_zero_vector_and_an_unknown_class_is_an_error():
    assert not K.vector([], "objects").any()
    with pytest.raises(KeyError):
        K.vector(items("unicorn"), "objects")


def test_dim_matches_what_vector_returns():
    for variant in K.VARIANTS:
        assert K.vector([], variant).shape == (K.dim(variant),)
    with pytest.raises(ValueError):
        K.dim("faces")


def _store(tmp_path):
    rows = [
        {"uid": "a", "items": items("person")},
        {"uid": "b", "items": items("person", "cat")},
        {"uid": "c", "items": []},
        {"uid": "d", "items": items("car", "car", "car")},
    ]
    append_rows(tmp_path, "train", "objects", rows)
    return ["a", "b", "c", "d"]


def test_matrix_follows_the_order_asked_for(tmp_path):
    _store(tmp_path)
    m = K.matrix(tmp_path, "train", ["d", "a"], "person")
    assert m.shape == (2, 1) and m[0, 0] == 0 and m[1, 0] > 0


def test_a_missing_meme_is_an_error_not_a_zero_row(tmp_path):
    _store(tmp_path)
    with pytest.raises(ValueError, match="no object detections"):
        K.matrix(tmp_path, "train", ["a", "zzz"], "objects")


def test_shuffle_is_a_permutation_fixed_by_seed_and_not_the_identity(tmp_path):
    uids = _store(tmp_path)
    plain = K.matrix(tmp_path, "train", uids, "objects")
    one = K.matrix(tmp_path, "train", uids, "objects", "shuffled")
    two = K.matrix(tmp_path, "train", uids, "objects", "shuffled")
    assert np.array_equal(one, two)
    assert sorted(map(tuple, one.tolist())) == sorted(map(tuple, plain.tolist()))
    assert not np.array_equal(one, plain)  # fixed seed, checked once: not identity


def test_unknown_control_is_refused(tmp_path):
    uids = _store(tmp_path)
    with pytest.raises(ValueError):
        K.matrix(tmp_path, "train", uids, "objects", "mirrored")


def test_provenance_needs_the_meta_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        K.provenance(tmp_path)
    (tmp_path / "meta.objects.json").write_text(
        '{"model": "m", "revision": "r", "threshold": 0.7, "extra": 1}'
    )
    assert K.provenance(tmp_path) == {"model": "m", "revision": "r", "threshold": 0.7}


def test_model_with_knowledge_takes_it_and_one_without_does_not():
    cfg = ModelConfig(projection_dim=8, pre_output_dim=8)
    with_k = MemeClassifier(cfg, 4, 4, num_classes=2, knowledge_dim=3)
    without = MemeClassifier(cfg, 4, 4, num_classes=2)
    img, txt = torch.randn(5, 4), torch.randn(5, 4)
    assert with_k(img, txt, torch.randn(5, 3)).shape == (5, 2)
    # a zero-width tensor is what a run without knowledge passes in
    assert without(img, txt, torch.zeros(5, 0)).shape == (5, 2)
    with pytest.raises(ValueError, match="got none"):
        with_k(img, txt, torch.zeros(5, 0))


def test_a_model_without_knowledge_consumes_the_random_stream_as_before():
    cfg = ModelConfig(projection_dim=8, pre_output_dim=8)
    torch.manual_seed(0)
    a = MemeClassifier(cfg, 4, 4, num_classes=2)
    torch.manual_seed(0)
    b = MemeClassifier(cfg, 4, 4, num_classes=2, knowledge_dim=0)
    assert all(
        torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True)
    )


def test_cell_names_keep_every_variant_apart():
    def name(**kw):
        c = Config()
        for k, v in kw.items():
            setattr(c.model, k, v)
        return cell_name(c)

    assert name() == "concat"
    assert name(knowledge="objects") == "concat+objects"
    assert name(knowledge="objects", knowledge_control="shuffled") == (
        "concat+objects-shuffled"
    )
    assert name(knowledge="person") != name(knowledge="nonperson")


def test_config_refuses_a_control_without_knowledge_and_a_typo():
    c = Config()
    c.model.knowledge_control = "shuffled"
    with pytest.raises(ValueError, match="needs a knowledge variant"):
        validate(c)
    c = Config()
    c.model.knowledge = "objekts"
    with pytest.raises(ValueError):
        validate(c)
