import torch

from hi_extrapolation_model.models.factories import build_model
from hi_extrapolation_model.models.latentrepresentation.dictionnarylearning import (
    DictionnaryRepresentation,
)
from hi_extrapolation_model.trainers.factories import build_objective
from hi_extrapolation_model.trainers.losses import (
    DictionaryAlphaSmoothnessLoss,
    DictionaryAtomDiversityLoss,
    DictionaryDynamicsLoss,
    DictionaryMonotonicityLoss,
    DictionarySparsityLoss,
)


def _model_dic_config():
    return {
        "model": {
            "name": "model_dic_latent",
            "params": {
                "full_input_key": "x_full",
                "context_input_key": "x_context",
            },
        },
        "encoder": None,
        "backbone": {
            "name": "gru",
            "params": {
                "input_dim": 5,
                "hidden_dim": 4,
                "num_layers": 1,
                "dropout": 0.0,
            },
        },
        "representationlatent": {
            "name": "dictionary",
            "params": {
                "latent_dim": 4,
                "context_dim": 3,
                "n_degradation_atoms": 6,
                "hidden_dim": 8,
                "sparsity_mode": "topk",
                "topk": 2,
            },
        },
        "head": {
            "name": "film",
            "params": {
                "state_dim": 4,
                "context_dim": 3,
                "hidden_dim": 7,
                "out_dim": 1,
            },
        },
    }


def _batch(batch_size=2, seq_len=6):
    return {
        "x_full": torch.randn(batch_size, seq_len, 5),
        "x_context": torch.randn(batch_size, seq_len, 3),
        "y": torch.randn(batch_size, seq_len, 1),
        "lengths": torch.tensor([seq_len, seq_len - 2], dtype=torch.long),
        "mask": torch.tensor(
            [
                [True] * seq_len,
                [True] * (seq_len - 2) + [False] * 2,
            ],
            dtype=torch.bool,
        ),
    }


def test_dictionary_representation_builds_next_latent_from_current_latent_and_atoms():
    torch.manual_seed(0)
    representation = DictionnaryRepresentation(
        latent_dim=4,
        context_dim=3,
        n_degradation_atoms=6,
        hidden_dim=8,
        sparsity_mode="topk",
        topk=2,
    )
    z = torch.randn(2, 5, 4)
    context = torch.randn(2, 5, 3)

    out = representation(z, context)

    expected_delta = out["alpha"] @ out["degradation_atoms"] + representation.bias
    assert out["z_next_hat"].shape == z.shape
    assert out["alpha"].shape == (2, 5, 6)
    assert out["gate"].shape == (2, 5, 6)
    assert torch.all(out["gate"].sum(dim=-1) == 2)
    assert torch.allclose(out["delta_usure"], expected_delta)
    assert torch.allclose(out["z_next_hat"], z + expected_delta)
    assert torch.allclose(out["z_hat"], out["z_next_hat"])


def test_model_dic_learning_returns_dictionary_outputs_with_expected_shapes():
    torch.manual_seed(0)
    model = build_model(_model_dic_config())
    batch = _batch()

    out = model(batch, debug=True)

    assert out["preds"].shape == (2, 6, 1)
    assert out["backbone_out"].shape == (2, 6, 4)
    assert out["z_next_hat"].shape == (2, 6, 4)
    assert out["dictionary_alpha"].shape == (2, 6, 6)
    assert out["dictionary_gate"].shape == (2, 6, 6)
    assert out["dictionary_atoms"].shape == (6, 4)
    assert torch.all(out["dictionary_gate"].sum(dim=-1) == 2)
    assert torch.allclose(
        out["z_next_hat"],
        out["backbone_out"] + out["dictionary_out"]["delta_usure"],
    )
    assert torch.all(out["preds"][1, 4:] == 0.0)


def test_dictionary_dynamics_loss_compares_predicted_next_state_to_next_latent():
    z = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]]])
    z_next_hat = torch.tensor([[[1.0, 2.0], [9.0, 9.0], [0.0, 0.0]]])
    batch = {
        "mask": torch.tensor([[True, True, False]]),
    }
    loss_module = DictionaryDynamicsLoss(weight=2.0)

    loss, logs = loss_module(
        {
            "backbone_out": z,
            "z_next_hat": z_next_hat,
        },
        batch,
        epoch=1,
    )

    expected_unweighted = torch.tensor(0.5)
    assert logs["dictionary_dynamics_loss"] == expected_unweighted
    assert logs["dictionary_dynamics_weight"] == 2.0
    assert loss == expected_unweighted * 2.0


def test_dictionary_dynamics_loss_is_available_from_training_objective():
    objective = build_objective(
        {
            "primary": {"name": "masked_mse"},
            "auxiliary": {
                "dictionary_dynamics": {
                    "enabled": True,
                    "name": "dictionary_dynamics",
                    "weight": 0.25,
                    "params": {},
                }
            },
        }
    )

    assert isinstance(
        objective.auxiliary_losses["dictionary_dynamics"],
        DictionaryDynamicsLoss,
    )


def test_dictionary_sparsity_loss_uses_valid_steps_and_logs_active_atoms():
    loss_module = DictionarySparsityLoss(weight=0.5)
    alpha = torch.tensor([[[1.0, 0.0, 3.0], [9.0, 9.0, 9.0]]])
    gate = torch.tensor([[[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]])
    batch = {"mask": torch.tensor([[True, False]])}

    loss, logs = loss_module(
        {
            "dictionary_out": {
                "alpha": alpha,
                "l0_probability": gate,
                "gate": gate,
            }
        },
        batch,
        epoch=1,
    )

    expected_unweighted = torch.tensor((1.0 + 0.0 + 3.0) / 3.0)
    assert logs["dictionary_sparsity_loss"] == expected_unweighted
    assert logs["dictionary_sparsity_weight"] == 0.5
    assert logs["dictionary_active_atoms_mean"] == 2.0
    assert loss == expected_unweighted * 0.5


def test_dictionary_sparsity_loss_is_available_from_training_objective():
    objective = build_objective(
        {
            "primary": {"name": "masked_mse"},
            "auxiliary": {
                "dictionary_sparsity": {
                    "enabled": True,
                    "name": "dictionary_sparsity",
                    "weight": 0.001,
                    "params": {"mode": "l1_alpha"},
                }
            },
        }
    )

    assert isinstance(
        objective.auxiliary_losses["dictionary_sparsity"],
        DictionarySparsityLoss,
    )


def test_dictionary_atom_diversity_loss_penalizes_redundant_atoms():
    loss_module = DictionaryAtomDiversityLoss(weight=0.3)
    atoms = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ]
    )

    loss, logs = loss_module(
        {
            "dictionary_out": {
                "degradation_atoms": atoms,
            }
        },
        batch={},
        epoch=1,
    )

    expected_unweighted = torch.tensor(1.0 / 3.0)
    assert torch.allclose(logs["dictionary_atom_diversity_loss"], expected_unweighted)
    assert logs["dictionary_atom_diversity_weight"] == 0.3
    assert torch.allclose(logs["dictionary_atom_mean_abs_cosine"], expected_unweighted)
    assert torch.allclose(logs["dictionary_atom_max_abs_cosine"], torch.tensor(1.0))
    assert torch.allclose(loss, expected_unweighted * 0.3)


def test_dictionary_alpha_smoothness_loss_uses_only_valid_adjacent_steps():
    loss_module = DictionaryAlphaSmoothnessLoss(weight=2.0, mode="l1")
    alpha = torch.tensor(
        [
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [5.0, 5.0],
                [9.0, 9.0],
            ]
        ]
    )
    batch = {"mask": torch.tensor([[True, True, False, True]])}

    loss, logs = loss_module(
        {
            "dictionary_out": {
                "alpha": alpha,
            }
        },
        batch,
        epoch=1,
    )

    expected_unweighted = torch.tensor(1.0)
    assert torch.allclose(logs["dictionary_alpha_smoothness_loss"], expected_unweighted)
    assert logs["dictionary_alpha_smoothness_weight"] == 2.0
    assert torch.allclose(logs["dictionary_alpha_mean_abs_step"], expected_unweighted)
    assert torch.allclose(loss, expected_unweighted * 2.0)


def test_dictionary_monotonicity_loss_penalizes_decreases_in_selected_target():
    loss_module = DictionaryMonotonicityLoss(weight=0.5, target="alpha_sum")
    alpha = torch.tensor(
        [
            [
                [1.0, 1.0],
                [2.0, 0.5],
                [1.0, 0.25],
            ]
        ]
    )
    batch = {"mask": torch.tensor([[True, True, True]])}

    loss, logs = loss_module(
        {
            "dictionary_out": {
                "alpha": alpha,
            }
        },
        batch,
        epoch=1,
    )

    expected_unweighted = torch.tensor(0.625)
    assert torch.allclose(logs["dictionary_monotonicity_loss"], expected_unweighted)
    assert logs["dictionary_monotonicity_weight"] == 0.5
    assert torch.allclose(
        logs["dictionary_monotonicity_violation_fraction"],
        torch.tensor(0.5),
    )
    assert torch.allclose(loss, expected_unweighted * 0.5)


def test_dictionary_regularization_losses_are_available_from_training_objective():
    objective = build_objective(
        {
            "primary": {"name": "masked_mse"},
            "auxiliary": {
                "dictionary_atom_diversity": {
                    "enabled": True,
                    "name": "dict_atom_diversity",
                    "weight": 0.001,
                    "params": {"mode": "squared_cosine"},
                },
                "dictionary_alpha_smoothness": {
                    "enabled": True,
                    "name": "dict_alpha_smoothness",
                    "weight": 0.001,
                    "params": {"target": "alpha", "mode": "l1"},
                },
                "dictionary_monotonicity": {
                    "enabled": True,
                    "name": "dict_monotonicity",
                    "weight": 0.001,
                    "params": {"target": "alpha_sum"},
                },
            },
        }
    )

    assert isinstance(
        objective.auxiliary_losses["dictionary_atom_diversity"],
        DictionaryAtomDiversityLoss,
    )
    assert isinstance(
        objective.auxiliary_losses["dictionary_alpha_smoothness"],
        DictionaryAlphaSmoothnessLoss,
    )
    assert isinstance(
        objective.auxiliary_losses["dictionary_monotonicity"],
        DictionaryMonotonicityLoss,
    )


def test_dictionary_regularization_losses_contribute_to_training_objective_logs():
    objective = build_objective(
        {
            "primary": {"name": "masked_mse"},
            "auxiliary": {
                "dictionary_atom_diversity": {
                    "enabled": True,
                    "name": "dictionary_atom_diversity",
                    "weight": 1.0,
                    "params": {"mode": "squared_cosine"},
                },
                "dictionary_alpha_smoothness": {
                    "enabled": True,
                    "name": "dictionary_alpha_smoothness",
                    "weight": 1.0,
                    "params": {"target": "alpha", "mode": "l1"},
                },
                "dictionary_monotonicity": {
                    "enabled": True,
                    "name": "dictionary_monotonicity",
                    "weight": 1.0,
                    "params": {"target": "alpha_sum"},
                },
            },
        }
    )
    outputs = {
        "preds": torch.zeros(1, 3, 1),
        "dictionary_out": {
            "degradation_atoms": torch.tensor(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                ]
            ),
            "alpha": torch.tensor(
                [
                    [
                        [0.0, 1.0],
                        [2.0, 1.0],
                        [0.5, 0.5],
                    ]
                ]
            ),
        },
    }
    batch = {
        "y": torch.zeros(1, 3, 1),
        "mask": torch.tensor([[True, True, True]]),
    }

    loss, logs = objective(outputs, batch, epoch=1)

    assert torch.isfinite(loss)
    assert set(
        [
            "loss",
            "pred_loss",
            "dictionary_atom_diversity_loss",
            "dictionary_alpha_smoothness_loss",
            "dictionary_monotonicity_loss",
        ]
    ).issubset(logs)
    assert logs["loss"] > logs["pred_loss"]
