import torch

from src.utils.pooling import mean_pool


def test_padding_is_excluded_from_the_average():
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.allclose(mean_pool(hidden, mask), torch.tensor([[2.0, 2.0]]))


def test_a_meme_s_feature_does_not_depend_on_its_batch_neighbours():
    """The same caption padded to different lengths must pool to the same vector."""
    short = torch.tensor([[[2.0, 4.0], [4.0, 8.0]]])
    padded = torch.cat([short, torch.zeros(1, 3, 2)], dim=1)
    a = mean_pool(short, torch.ones(1, 2))
    b = mean_pool(padded, torch.tensor([[1, 1, 0, 0, 0]]))
    assert torch.allclose(a, b)


def test_an_empty_caption_does_not_divide_by_zero():
    out = mean_pool(torch.zeros(1, 3, 2), torch.zeros(1, 3))
    assert torch.isfinite(out).all()
