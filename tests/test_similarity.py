import pytest
import torch

from src.utils.similarity import nearest


def test_an_identical_row_is_found_with_similarity_one():
    ref = torch.eye(4)
    sim, idx = nearest(ref, ref[[2, 0]])
    assert sim.tolist() == pytest.approx([1.0, 1.0])
    assert idx.tolist() == [2, 0]


def test_scale_does_not_matter():
    ref = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    sim, idx = nearest(ref, torch.tensor([[50.0, 0.0]]))
    assert sim.item() == pytest.approx(1.0) and idx.item() == 0


def test_orthogonal_vectors_have_zero_similarity():
    sim, _ = nearest(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]]))
    assert sim.item() == pytest.approx(0.0)


def test_a_zero_vector_does_not_produce_nan():
    sim, _ = nearest(torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2))
    assert torch.isfinite(sim).all()


def test_mismatched_widths_are_refused():
    with pytest.raises(ValueError, match="widths differ"):
        nearest(torch.zeros(2, 3), torch.zeros(2, 4))
