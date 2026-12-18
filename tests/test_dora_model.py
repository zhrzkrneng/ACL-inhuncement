"""DORA's head, loss and probability helpers, on random tensors.

The three "released behaviour" tests pin quirks of the authors' script that this
reproduction keeps on purpose. If one fails, someone has made the model cleaner
than the thing being reproduced; that may be right, but it has to be a decision
and not an accident.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight

from src.dora.model import (
    DORA,
    ReleasedDORAHead,
    balanced_class_weights,
    make_loss,
    to_probabilities,
)
from tests.dora_helpers import IMAGE_DIM, WIDTH, TinyImage, TinyText

BATCH = 3


def head(n_outputs=1, tokens=50):
    return ReleasedDORAHead(
        n_outputs, heads=2, width=WIDTH, image_dim=IMAGE_DIM, tokens=tokens
    ).eval()


def test_shapes():
    out = head(4)(torch.randn(BATCH, IMAGE_DIM), torch.randn(BATCH, 50, WIDTH))
    assert out.shape == (BATCH, 4)
    assert ((out > 0) & (out < 1)).all()  # sigmoid, for one class or several


def test_wrong_caption_length_is_refused():
    with pytest.raises(ValueError, match="50"):
        head()(torch.randn(BATCH, IMAGE_DIM), torch.randn(BATCH, 49, WIDTH))


def test_released_behaviour_image_is_one_vector_repeated():
    """The released script reaches 50 image slots by average-pooling a length-1
    sequence to length 50. That is a copy, and `expand` must equal it exactly."""
    h = head()
    vector = torch.randn(BATCH, IMAGE_DIM)
    ours = h.image_tokens(vector)
    projected = h.visual_linear(vector).unsqueeze(1)  # (B, 1, W)
    theirs = F.adaptive_avg_pool1d(projected.permute(0, 2, 1), 50).permute(0, 2, 1)
    assert torch.equal(ours, theirs)
    assert torch.equal(ours[:, 0], ours[:, 49])


def test_released_behaviour_second_branch_cannot_see_the_caption():
    h = head()
    vector = torch.randn(BATCH, IMAGE_DIM)
    a, b = torch.randn(BATCH, 50, WIDTH), torch.randn(BATCH, 50, WIDTH)
    with torch.no_grad():
        first_a, second_a, _ = h.branches(vector, a)
        first_b, second_b, _ = h.branches(vector, b)
    assert not torch.allclose(first_a, first_b, atol=1e-4)  # mixes both modalities
    assert torch.allclose(second_a, second_b, atol=1e-5)  # a function of the image


def test_released_behaviour_padding_is_averaged_in():
    """No mask reaches the head: changing a padded position changes the output."""
    h = head()
    vector = torch.randn(BATCH, IMAGE_DIM)
    text = torch.randn(BATCH, 50, WIDTH)
    changed = text.clone()
    changed[:, 49] += 1.0  # the last slot, where a short caption has padding
    with torch.no_grad():
        assert not torch.allclose(h(vector, text), h(vector, changed), atol=1e-6)


def test_both_branches_share_one_attention_module():
    h = head()
    attention_parameters = {id(p) for p in h.attention.parameters()}
    all_parameters = {id(p) for p in h.parameters()}
    # visual_linear (2) + attention (4: in_proj w/b, out_proj w/b) + classifier (4)
    assert len(all_parameters) == 2 + len(attention_parameters) + 4


def test_image_encoder_is_frozen_and_text_encoder_trains():
    model = DORA(TinyImage(), TinyText(), 1, heads=2, width=WIDTH, image_dim=IMAGE_DIM)
    model.train()
    assert not model.image_encoder.training  # train() does not unfreeze it
    out = model(torch.randn(BATCH, 3, 4, 4), torch.randint(0, 20, (BATCH, 50)), None)
    out.sum().backward()
    assert all(p.grad is None for p in model.image_encoder.parameters())
    assert model.text_encoder.embedding.weight.grad is not None
    assert model.head.visual_linear.weight.grad is not None


def test_balanced_class_weights_match_sklearn():
    labels = np.array([0] * 10 + [1] * 3 + [2] * 5 + [3] * 2)
    ours = balanced_class_weights(labels, 4).numpy()
    theirs = compute_class_weight("balanced", classes=np.arange(4), y=labels)
    assert np.allclose(ours, theirs)


def test_balanced_class_weights_refuse_an_absent_class():
    with pytest.raises(ValueError, match="no example"):
        balanced_class_weights(np.array([0, 0, 1, 1]), 4)


def test_task1_loss_is_unweighted_bce_on_the_sigmoid_output():
    outputs = torch.tensor([[0.9], [0.2], [0.6]])
    labels = torch.tensor([1, 0, 0])
    expected = F.binary_cross_entropy(outputs.squeeze(1), labels.float())
    assert torch.isclose(make_loss("task1", None)(outputs, labels), expected)


def test_task2_loss_is_weighted_cross_entropy_on_sigmoid_outputs():
    outputs = torch.tensor([[0.9, 0.1, 0.2, 0.3], [0.2, 0.7, 0.4, 0.1]])
    labels = torch.tensor([0, 2])
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected = F.cross_entropy(outputs, labels, weight=weights)
    assert torch.isclose(make_loss("task2", weights)(outputs, labels), expected)


def test_probabilities_sum_to_one_and_keep_the_prediction():
    one = torch.tensor([[0.8], [0.3]])
    p = to_probabilities(one, "task1")
    assert p.shape == (2, 2) and torch.allclose(p.sum(1), torch.ones(2))
    assert p.argmax(1).tolist() == [1, 0]

    four = torch.tensor([[0.2, 0.9, 0.4, 0.1], [0.5, 0.1, 0.6, 0.6]])
    q = to_probabilities(four, "task2")
    assert torch.allclose(q.sum(1), torch.ones(2))
    assert torch.equal(q.argmax(1), four.argmax(1))


def test_probabilities_survive_a_row_of_zeros():
    q = to_probabilities(torch.zeros(1, 4), "task2")
    assert torch.isfinite(q).all()
