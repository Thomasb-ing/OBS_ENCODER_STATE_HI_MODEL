import torch
import torch.nn as nn
import pytest

from hi_extrapolation_model.trainers.factories import build_objective
from hi_extrapolation_model.trainers.loops import train_one_epoch
from hi_extrapolation_model.trainers.losses import (
    LatentTransitionLoss,
    TrainingObjective,
    latent_transition_loss,
)


def _batch(batch_size=2, seq_len=4, state_dim=3, context_dim=2):
    return {
        "x_full": torch.randn(batch_size, seq_len, 5),
        "x_context": torch.randn(batch_size, seq_len, context_dim),
        "y": torch.randn(batch_size, seq_len, 1),
        "mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
    }


class IdentityTransition(nn.Module):
    def forward(self, z_t, c_next):
        return z_t


class AddCurrentAndContextTransition(nn.Module):
    def forward(self, z_history, c_next):
        return z_history[:, :1] + c_next[:, :1]


class LinearTransition(nn.Module):
    def __init__(self, input_state_dim, context_dim=1, output_dim=1):
        super().__init__()
        self.linear = nn.Linear(input_state_dim + context_dim, output_dim)

    def forward(self, z_history, c_next):
        return self.linear(torch.cat([z_history, c_next], dim=-1))


class TinyObjectiveModel(nn.Module):
    def __init__(self, input_dim=5, state_dim=3, context_dim=2):
        super().__init__()
        self.backbone = nn.Linear(input_dim, state_dim)
        self.head = nn.Linear(state_dim + context_dim, 1)

    def forward(self, batch):
        z = self.backbone(batch["x_full"])
        preds = self.head(torch.cat([z, batch["x_context"]], dim=-1))
        return {"preds": preds, "backbone_out": z}


def masked_mae(preds, targets, mask):
    mask = mask.unsqueeze(-1).expand_as(preds)
    return torch.abs(preds - targets)[mask].mean()


def _fit_transition_loss(z, context, mask, tau, steps=300, lr=0.05):
    transition = LinearTransition(input_state_dim=tau * z.size(-1), context_dim=context.size(-1), output_dim=z.size(-1))
    optimizer = torch.optim.Adam(transition.parameters(), lr=lr)

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = latent_transition_loss(z, context, mask, transition_model=transition, tau=tau)
        loss.backward()
        optimizer.step()

    return latent_transition_loss(z, context, mask, transition_model=transition, tau=tau).detach()


def test_build_objective_uses_registry_aliases_and_exposes_auxiliary_params():
    objective = build_objective(
        {
            "primary": {"name": "mse"},
            "auxiliary": {
                "transition_aux": {
                    "enabled": True,
                    "name": "transition",
                    "weight": "0.05",
                    "warmup_epochs": 1,
                    "rampup_epochs": 2,
                    "params": {
                        "state_dim": 3,
                        "context_dim": 2,
                        "hidden_dim": 4,
                    },
                },
                "disabled_aux": {
                    "enabled": False,
                    "name": "transition",
                    "params": {
                        "state_dim": 3,
                        "context_dim": 2,
                        "hidden_dim": 4,
                    },
                },
            },
        }
    )

    assert isinstance(objective, TrainingObjective)
    assert list(objective.auxiliary_losses.keys()) == ["transition_aux"]
    assert sum(p.numel() for p in objective.parameters()) > 0


def test_rul_auxiliary_loss_is_trainable_and_logged():
    objective = build_objective(
        {
            "primary": {"name": "masked_mse"},
            "auxiliary": {
                "rul_aux": {
                    "enabled": True,
                    "name": "rul_auxiliary",
                    "weight": 0.05,
                    "params": {
                        "state_dim": 2,
                        "cap": 130,
                        "hidden_dim": 4,
                    },
                }
            },
        }
    )
    z = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
    batch = {
        "y": torch.zeros(1, 2, 1),
        "rul_eff": torch.tensor([[130.0, 65.0]]),
        "mask": torch.ones(1, 2, dtype=torch.bool),
    }
    loss, logs = objective({"preds": torch.zeros_like(batch["y"]), "backbone_out": z}, batch)
    loss.backward()
    assert loss.item() > 0.0
    assert logs["rul_aux_weight"] == pytest.approx(0.05)
    assert logs["rul_aux_rmse"].item() >= 0.0
    assert any(p.grad is not None for p in objective.parameters())


def test_latent_transition_loss_masks_pairs_and_detaches_target():
    z = torch.randn(1, 3, 2, requires_grad=True)
    context = torch.randn(1, 3, 1)
    mask = torch.tensor([[True, True, True]])

    loss = latent_transition_loss(z, context, mask, transition_model=IdentityTransition())
    loss.backward()

    assert torch.isfinite(loss)
    assert z.grad is not None
    assert z.grad[:, 0, :].abs().sum() > 0
    assert torch.allclose(z.grad[:, -1, :], torch.zeros_like(z.grad[:, -1, :]))


def test_latent_transition_loss_tau1_uses_current_state_and_current_context():
    z = torch.tensor([[[0.0], [10.0], [20.0]]])
    context = torch.tensor([[[1.0], [2.0], [3.0]]])
    mask = torch.tensor([[True, True, True]])

    loss = latent_transition_loss(
        z,
        context,
        mask,
        transition_model=AddCurrentAndContextTransition(),
        tau=1,
    )

    expected = torch.tensor((((0.0 + 1.0) - 10.0) ** 2 + ((10.0 + 2.0) - 20.0) ** 2) / 2)
    assert loss == pytest.approx(expected)


def test_latent_transition_loss_tau2_uses_reversed_history_and_aligned_context():
    z = torch.tensor([[[0.0], [10.0], [20.0], [30.0]]])
    context = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    mask = torch.tensor([[True, True, True, True]])

    loss = latent_transition_loss(
        z,
        context,
        mask,
        transition_model=AddCurrentAndContextTransition(),
        tau=2,
    )

    expected = torch.tensor((((10.0 + 2.0) - 20.0) ** 2 + ((20.0 + 3.0) - 30.0) ** 2) / 2)
    assert loss == pytest.approx(expected)


def test_latent_transition_loss_tau2_returns_zero_when_history_window_is_masked():
    z = torch.randn(1, 4, 2, requires_grad=True)
    context = torch.randn(1, 4, 1)
    mask = torch.tensor([[True, False, True, True]])

    loss = latent_transition_loss(
        z,
        context,
        mask,
        transition_model=AddCurrentAndContextTransition(),
        tau=2,
    )

    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_latent_transition_loss_rejects_invalid_tau():
    z = torch.randn(1, 3, 2)
    context = torch.randn(1, 3, 1)
    mask = torch.ones(1, 3, dtype=torch.bool)

    with pytest.raises(ValueError, match="tau"):
        latent_transition_loss(z, context, mask, transition_model=IdentityTransition(), tau=0)


def test_latent_transition_loss_returns_zero_when_no_valid_pair():
    z = torch.randn(2, 1, 3, requires_grad=True)
    context = torch.randn(2, 1, 2)
    mask = torch.ones(2, 1, dtype=torch.bool)

    loss = latent_transition_loss(z, context, mask, transition_model=IdentityTransition())

    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_transition_weight_warmup_and_rampup():
    loss = LatentTransitionLoss(
        state_dim=3,
        context_dim=2,
        hidden_dim=4,
        weight=0.6,
        warmup_epochs=2,
        rampup_epochs=3,
    )

    assert loss.current_weight(1) == 0.0
    assert loss.current_weight(2) == 0.0
    assert loss.current_weight(3) == pytest.approx(0.2)
    assert loss.current_weight(5) == pytest.approx(0.6)
    assert loss.current_weight(6) == pytest.approx(0.6)


def test_train_loop_tracks_objective_loss_logs_and_metrics():
    torch.manual_seed(0)
    model = TinyObjectiveModel()
    objective = build_objective(
        {
            "primary": {"name": "masked_mse"},
            "auxiliary": {
                "latent_transition": {
                    "enabled": True,
                    "name": "latent_transition",
                    "weight": 0.1,
                    "params": {
                        "state_dim": 3,
                        "context_dim": 2,
                        "hidden_dim": 4,
                    },
                }
            },
        }
    )
    optimizer = torch.optim.SGD(nn.ModuleList([model, objective]).parameters(), lr=0.01)

    logs = train_one_epoch(
        model=model,
        loader=[_batch()],
        optimizer=optimizer,
        objective=objective,
        loss_fn=None,
        metric_fns={"masked_mae": masked_mae},
        device="cpu",
        epoch=1,
    )

    assert set(["loss", "pred_loss", "latent_transition_loss", "latent_transition_weight", "masked_mae"]).issubset(logs)
    assert logs["loss"] >= logs["pred_loss"]
    assert logs["latent_transition_weight"] == pytest.approx(0.1)
    assert torch.isfinite(torch.tensor(list(logs.values()))).all()


def test_optimizer_updates_objective_trainable_parameters():
    torch.manual_seed(0)
    model = TinyObjectiveModel()
    objective = build_objective(
        {
            "primary": {"name": "masked_mse"},
            "auxiliary": {
                "latent_transition": {
                    "enabled": True,
                    "name": "latent_transition",
                    "weight": 1.0,
                    "params": {
                        "state_dim": 3,
                        "context_dim": 2,
                        "hidden_dim": 4,
                    },
                }
            },
        }
    )
    transition = objective.auxiliary_losses["latent_transition"].transition
    before = transition.net[0].weight.detach().clone()

    optimizer = torch.optim.SGD(nn.ModuleList([model, objective]).parameters(), lr=0.1)
    train_one_epoch(
        model=model,
        loader=[_batch()],
        optimizer=optimizer,
        objective=objective,
        loss_fn=None,
        metric_fns={},
        device="cpu",
        epoch=1,
    )

    after = transition.net[0].weight.detach()
    assert not torch.allclose(before, after)


def test_latent_transition_loss_with_tau_greater_than_one_logs_markov_terms():
    torch.manual_seed(0)
    loss_module = LatentTransitionLoss(
        state_dim=3,
        context_dim=2,
        hidden_dim=4,
        weight=0.5,
        tau=2,
        delta=0.05,
        lambda_markov=1.0,
    )
    outputs = {"backbone_out": torch.randn(2, 5, 3)}
    batch = {
        "x_context": torch.randn(2, 5, 2),
        "mask": torch.ones(2, 5, dtype=torch.bool),
    }

    loss, logs = loss_module(outputs, batch, epoch=1)

    assert torch.isfinite(loss)
    assert set(
        [
            "markov_loss",
            "latent_transition_loss",
            "latent_transition_with_past_loss",
            "latent_transition_history_gain",
            "latent_transition_markov_penalty",
            "latent_transition_weight",
        ]
    ).issubset(logs)
    assert logs["latent_transition_weight"] == pytest.approx(0.5)


def test_trained_transition_loss_separates_markovian_and_non_markovian_processes():
    torch.manual_seed(0)
    batch_size = 128
    context = torch.zeros(batch_size, 4, 1)
    mask = torch.ones(batch_size, 4, dtype=torch.bool)

    z_markov = torch.zeros(batch_size, 4, 1)
    z_markov[:, 0, 0] = torch.linspace(-1.0, 1.0, batch_size)
    context[:, :, 0] = torch.linspace(-0.5, 0.5, 4)
    for t in range(3):
        z_markov[:, t + 1, 0] = 0.7 * z_markov[:, t, 0] + 0.3 * context[:, t, 0]

    markov_tau1_loss = _fit_transition_loss(z_markov, context, mask, tau=1)
    assert markov_tau1_loss.item() < 1e-5

    z_non_markov = torch.zeros(batch_size, 3, 1)
    context_non_markov = torch.zeros(batch_size, 3, 1)
    mask_non_markov = torch.ones(batch_size, 3, dtype=torch.bool)
    past = torch.where(
        torch.arange(batch_size) % 2 == 0,
        torch.tensor(1.0),
        torch.tensor(-1.0),
    )
    z_non_markov[:, 0, 0] = past
    z_non_markov[:, 1, 0] = 0.0
    z_non_markov[:, 2, 0] = past

    non_markov_tau1_loss = _fit_transition_loss(
        z_non_markov,
        context_non_markov,
        mask_non_markov,
        tau=1,
    )
    non_markov_tau2_loss = _fit_transition_loss(
        z_non_markov,
        context_non_markov,
        mask_non_markov,
        tau=2,
    )

    assert non_markov_tau1_loss.item() > 0.2
    assert non_markov_tau2_loss.item() < 1e-5
