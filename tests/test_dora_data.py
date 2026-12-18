import numpy as np
import pytest
import torch
from PIL import Image

from src.data.bhm import Record, load_records
from src.dora.data import (
    CLIP,
    IMAGENET,
    MemeDataset,
    load_image,
    make_collate,
    make_loader,
)
from tests.dora_helpers import FakeTokenizer


def test_a_white_image_standardises_to_the_published_constants(tmp_path):
    Image.new("RGB", (40, 30), (255, 255, 255)).save(tmp_path / "w.png")
    for mean, std in (IMAGENET, CLIP):
        tensor = load_image(tmp_path / "w.png", mean, std)
        assert tensor.shape == (3, 224, 224) and tensor.dtype == torch.float32
        expected = (1 - torch.tensor(mean)) / torch.tensor(std)
        assert torch.allclose(tensor[:, 0, 0], expected, atol=1e-5)


def test_clip_constants_are_clips_not_imagenets():
    # Pinned: transformers ships these as OPENAI_CLIP_MEAN / OPENAI_CLIP_STD.
    assert CLIP[0] == (0.48145466, 0.4578275, 0.40821073)
    assert CLIP[1] == (0.26862954, 0.26130258, 0.27577711)
    assert CLIP != IMAGENET


@pytest.mark.parametrize("mode", ["RGBA", "L", "P"])
def test_images_that_are_not_rgb_still_load(tmp_path, mode):
    Image.new(mode, (10, 10)).save(tmp_path / "x.png")
    assert load_image(tmp_path / "x.png", *IMAGENET).shape == (3, 224, 224)


def test_the_image_is_squashed_not_cropped(tmp_path):
    # Left half black, right half white, in a wide image: a centre crop would drop
    # the edges, a squash keeps both halves.
    array = np.zeros((20, 80, 3), dtype=np.uint8)
    array[:, 40:] = 255
    Image.fromarray(array).save(tmp_path / "half.png")
    t = load_image(tmp_path / "half.png", (0, 0, 0), (1, 1, 1))
    assert t[:, :, 5].mean() < 0.05 and t[:, :, 218].mean() > 0.95


def test_unknown_normalisation_is_refused(bhm_root):
    with pytest.raises(ValueError, match="normalisation"):
        MemeDataset([], bhm_root, "nope")


def test_dataset_reads_the_synthetic_corpus(bhm_root):
    records = load_records(bhm_root, "task1", "valid")
    ds = MemeDataset(records, bhm_root)
    assert len(ds) == 8 and ds.uids[0] == "valid_0.jpg"
    assert ds.labels.dtype == np.int64
    item = ds[0]
    assert item["pixel_values"].shape == (3, 224, 224)
    assert item["caption"] == "caption 0"  # runs of spaces collapsed on load


def test_collate_pads_to_max_length_and_stacks(bhm_root):
    ds = MemeDataset(load_records(bhm_root, "task1", "valid"), bhm_root)
    tokenizer = FakeTokenizer()
    batch = make_collate(tokenizer, 50)([ds[0], ds[1], ds[2]])
    assert batch["pixel_values"].shape == (3, 3, 224, 224)
    assert batch["input_ids"].shape == (3, 50) and batch["attention_mask"].shape == (
        3,
        50,
    )
    assert batch["labels"].tolist() == [r.label for r in ds.records[:3]]
    assert tokenizer.calls[0]["padding"] == "max_length"
    assert tokenizer.calls[0]["truncation"] is True


def test_shuffle_order_follows_the_generator_seed():
    records = [Record(f"{i}.png", "c", i % 2) for i in range(12)]

    class Indexed(MemeDataset):
        def __getitem__(self, i):
            return {"pixel_values": torch.zeros(3, 1, 1), "caption": "c", "label": i}

    loader = make_loader(
        Indexed(records, "."), 4, make_collate(FakeTokenizer(), 5), shuffle=True, seed=3
    )

    def order(seed):
        loader.generator.manual_seed(seed)
        return [b["labels"].tolist() for b in loader]

    assert order(11) == order(11)
    assert order(11) != order(12)
    assert (
        make_loader(
            Indexed(records, "."), 4, make_collate(FakeTokenizer(), 5), shuffle=False
        ).generator
        is None
    )
