import torch

from hi_extrapolation_model.trainers.factories import (
    build_callbacks,
    build_early_stopping,
    build_metrics,
    build_optimizer,
    build_scheduler,
)
from hi_extrapolation_model.trainers.callbacks import EarlyStopping
from hi_extrapolation_model.trainers.trainer import TrainerConfig


def test_build_optimizer_accepts_yaml_name_params_style():
    model = torch.nn.Linear(2, 1)

    optimizer = build_optimizer(
        model,
        {
            "name": "adamw",
            "params": {
                "lr": "1e-3",
                "weight_decay": "1e-4",
            },
        },
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == 1e-3
    assert optimizer.param_groups[0]["weight_decay"] == 1e-4


def test_build_optimizer_keeps_flat_type_style_compatible():
    model = torch.nn.Linear(2, 1)

    optimizer = build_optimizer(
        model,
        {
            "type": "SGD",
            "lr": 0.1,
            "momentum": 0.9,
        },
    )

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert optimizer.param_groups[0]["momentum"] == 0.9


def test_build_scheduler_accepts_yaml_name_params_style():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    scheduler = build_scheduler(
        optimizer,
        {
            "enabled": True,
            "name": "reduce_on_plateau",
            "monitor": "loss",
            "interval": "epoch",
            "params": {
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
                "min_lr": "1e-6",
            },
        },
    )

    assert isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert scheduler.factor == 0.5
    assert scheduler.patience == 2
    assert scheduler.min_lrs == [1e-6]


def test_build_scheduler_returns_none_when_disabled():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    assert build_scheduler(optimizer, {"enabled": False}) is None


def test_build_metrics_accepts_structured_batch_config():
    metric_fns = build_metrics({"batch": ["masked_mae"]})

    assert list(metric_fns.keys()) == ["masked_mae"]
    y_pred = torch.tensor([[[1.0], [3.0]]])
    y_true = torch.tensor([[[2.0], [1.0]]])
    mask = torch.tensor([[True, False]])

    assert metric_fns["masked_mae"](y_pred, y_true, mask).item() == 1.0


def test_build_metrics_keeps_flat_list_compatible():
    metric_fns = build_metrics(["masked_mae"])

    assert list(metric_fns.keys()) == ["masked_mae"]


def test_build_metrics_rejects_non_batch_metrics():
    for metric_name in ["loss", "regularization_loss"]:
        try:
            build_metrics({"batch": [metric_name]})
        except ValueError as exc:
            assert "not a batch metric" in str(exc)
        else:
            raise AssertionError(f"{metric_name} should have been rejected")


def test_build_early_stopping_uses_trainer_monitor_and_casts_min_delta():
    trainer_cfg = TrainerConfig(
        epochs=10,
        monitor="loss",
        monitor_mode="min",
    )

    callback = build_early_stopping(
        {
            "enabled": True,
            "patience": 3,
            "min_delta": "1e-4",
        },
        trainer_cfg,
    )

    assert callback.monitor == "loss"
    assert callback.mode == "min"
    assert callback.patience == 3
    assert callback.min_delta == 1e-4


def test_build_callbacks_adds_early_stopping_from_training_config():
    trainer_cfg = TrainerConfig(
        epochs=10,
        monitor="loss",
        monitor_mode="min",
    )

    callbacks = build_callbacks(
        {
            "early_stopping": {
                "enabled": True,
                "patience": 3,
                "min_delta": "1e-4",
            },
            "tensorboard": {
                "enabled": False,
            },
        },
        trainer_cfg,
    )

    assert len(callbacks) == 1
    assert isinstance(callbacks[0], EarlyStopping)
    assert callbacks[0].monitor == "loss"


def test_build_callbacks_returns_empty_list_when_callbacks_disabled():
    trainer_cfg = TrainerConfig(epochs=10)

    callbacks = build_callbacks(
        {
            "early_stopping": {"enabled": False},
            "tensorboard": {"enabled": False},
        },
        trainer_cfg,
    )

    assert callbacks == []
