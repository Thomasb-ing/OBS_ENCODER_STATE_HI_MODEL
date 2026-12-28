import yaml
import torch
from pathlib import Path

from hi_extrapolation_model.models.factories import build_model
from hi_extrapolation_model.models.encoders.identity import IdentityEncoder
from hi_extrapolation_model.models.backbones.gru import GRUBackbone
from hi_extrapolation_model.models.heads.mlp import MLPConcatRegressor, MLPStateRegressor


CONFIG_PATH = Path(__file__).parent / "fixtures" / "config_model_test.yaml"


def _load_cfg():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_test_batch(batch_size=2, seq_len=20):
    return {
        "x_full": torch.randn(batch_size, seq_len, 25),
        "x_context": torch.randn(batch_size, seq_len, 18),
        "lengths": torch.tensor([20, 13], dtype=torch.long),
        "mask": torch.tensor(
            [
                [True] * 20,
                [True] * 13 + [False] * 7,
            ],
            dtype=torch.bool,
        ),
    }


def test_model_construction():
    cfg = _load_cfg()
    model = build_model(cfg).to("cpu")

    assert isinstance(model.encoder, IdentityEncoder)
    assert isinstance(model.backbone, GRUBackbone)
    assert isinstance(model.head, MLPConcatRegressor)

    assert model.full_input_key == "x_full"
    assert model.context_input_key == "x_context"


def test_model_component_dimensions():
    cfg = _load_cfg()
    model = build_model(cfg).to("cpu")

    # Backbone
    assert model.backbone.gru.input_size == 25
    assert model.backbone.gru.hidden_size == 128
    assert model.backbone.gru.num_layers == 2
    assert model.backbone.output_dim == 128

    # Head
    linear_layers = [m for m in model.head.net if isinstance(m, torch.nn.Linear)]
    assert len(linear_layers) == 3
    assert linear_layers[0].in_features == 146
    assert linear_layers[0].out_features == 64
    assert linear_layers[1].in_features == 64
    assert linear_layers[1].out_features == 64
    assert linear_layers[2].in_features == 64
    assert linear_layers[2].out_features == 4


def test_model_forward_output_shapes():
    cfg = _load_cfg()
    model = build_model(cfg).to("cpu")

    batch = _build_test_batch()
    out = model(batch,debug=True)

    assert "preds" in out
    assert "backbone_out" in out
    assert "fused" in out

    assert out["backbone_out"].shape == (2, 20, 128)
    assert out["fused"].shape == (2, 20, 146)
    assert out["preds"].shape == (2, 20, 4)


def test_scalar_regression_head_keeps_signal():
    head = MLPConcatRegressor(in_dim=8, hidden_dim=4, out_dim=1, dropout=0.0)
    head.eval()

    state = torch.randn(3, 5, 5)
    context = torch.randn(3, 5, 3)
    out = head(state, context)

    assert out.shape == (3, 5, 1)
    assert torch.std(out) > 0


def _state_only_cfg():
    cfg = _load_cfg()
    cfg["model"]["name"] = "ModelStateOnly"
    cfg["backbone"]["params"]["hidden_dim"] = 30
    cfg["head"] = {
        "name": "mlp_state",
        "params": {
            "in_dim": 30,
            "hidden_dim": 32,
            "out_dim": 1,
            "dropout": 0.0,
        },
    }
    return cfg


def test_state_only_model_uses_dedicated_head():
    model = build_model(_state_only_cfg()).to("cpu")
    model.eval()

    assert isinstance(model.head, MLPStateRegressor)

    batch = _build_test_batch()
    output = model(batch, debug=True)

    assert output["backbone_out"].shape == (2, 20, 30)
    assert output["preds"].shape == (2, 20, 1)
    assert torch.count_nonzero(output["preds"][1, 13:]) == 0


def test_state_only_predictions_do_not_depend_on_context():
    model = build_model(_state_only_cfg()).to("cpu")
    model.eval()
    batch = _build_test_batch()

    first = model(batch)["preds"]
    batch["x_context"] = torch.randn_like(batch["x_context"]) * 1000.0
    second = model(batch)["preds"]

    torch.testing.assert_close(first, second)
