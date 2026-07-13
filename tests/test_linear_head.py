import torch

from hi_extrapolation_model.models.factories import build_head


def test_build_linear_regression_head():
    head = build_head(
        {
            "name": "linear_regression",
            "params": {
                "in_dim": 7,
                "out_dim": 1,
            },
        }
    )

    state = torch.randn(2, 5, 4)
    context = torch.randn(2, 5, 3)
    y = head(state, context)

    assert y.shape == (2, 5, 1)
