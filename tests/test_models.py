import pytest
import torch

from src.config import ModelConfig
from src.models import MemeClassifier, fused_dim
from src.models.fusion import CrossModalFusion


@pytest.mark.parametrize(
    "fusion,expected", [("concat", 8), ("align", 4), ("cross", 16)]
)
def test_fused_width(fusion, expected):
    assert fused_dim(fusion, 4) == expected
    out = CrossModalFusion(fusion)(torch.randn(3, 4), torch.randn(3, 4))
    assert out.shape == (3, expected)


def test_align_is_the_diagonal_of_the_outer_product():
    a, b = torch.randn(2, 5), torch.randn(2, 5)
    cross = CrossModalFusion("cross")(a, b).view(2, 5, 5)
    assert torch.allclose(
        CrossModalFusion("align")(a, b), torch.diagonal(cross, dim1=1, dim2=2)
    )


def test_fusion_refuses_mismatched_widths():
    with pytest.raises(ValueError, match="must match"):
        CrossModalFusion("align")(torch.randn(2, 4), torch.randn(2, 5))


def test_unknown_fusion_is_refused():
    with pytest.raises(ValueError, match="unknown fusion"):
        CrossModalFusion("sum")


@pytest.mark.parametrize("classes", [2, 4])
def test_classifier_accepts_towers_of_different_width(classes):
    config = ModelConfig(fusion="concat", projection_dim=16, pre_output_dim=16)
    model = MemeClassifier(config, image_dim=512, text_dim=1024, num_classes=classes)
    logits = model(torch.randn(5, 512), torch.randn(5, 1024))
    assert logits.shape == (5, classes)


def test_a_single_class_head_is_refused():
    with pytest.raises(ValueError, match="at least two"):
        MemeClassifier(ModelConfig(), 4, 4, num_classes=1)


def test_cross_fusion_is_far_larger_than_align():
    big = MemeClassifier(
        ModelConfig(fusion="cross", projection_dim=32, pre_output_dim=8), 6, 6, 2
    )
    small = MemeClassifier(
        ModelConfig(fusion="align", projection_dim=32, pre_output_dim=8), 6, 6, 2
    )
    assert big.trainable_parameters() > 10 * small.trainable_parameters()
