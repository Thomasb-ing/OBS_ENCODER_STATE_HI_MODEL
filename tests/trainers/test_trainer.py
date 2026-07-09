from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from hi_extrapolation_model.models.factories import build_model
from hi_extrapolation_model.dataset.engine_dataset import EngineDataset
from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig
from hi_extrapolation_model.dataset.collate import engine_collate_fn


CONFIG_PATH = Path(__file__).parents[1] / "fixtures" / "config_model_test.yaml"


def _load_cfg():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_ready_fleet():
    g = torch.Generator().manual_seed(1234)

    fleet = {}
    lengths = [6, 8, 5, 7, 9, 4]

    for i, T in enumerate(lengths):
        x_full = torch.randn(T, 25, generator=g)
        x_context = torch.randn(T, 18, generator=g)

        # cible simple : fonction linéaire de x_context
        y = (
            0.5 * x_context[:, 0:1]
            - 0.2 * x_context[:, 1:2]
            + 0.1 * x_context[:, 2:3]
        )

        fleet[f"ESN_{i:03d}"] = {
            "x_full": x_full.numpy(),
            "x_context": x_context.numpy(),
            "y": y.numpy(),
            "length": T,
        }

    return fleet

class TinyPointwiseModel(torch.nn.Module):
    def __init__(self, context_dim=3, output_dim=1):
        super().__init__()
        self.linear = torch.nn.Linear(context_dim, output_dim)

    def forward(self, x_full, x_context, lengths=None, mask=None):
        return {"preds":self.linear(x_context)}


def masked_mae(y_pred, y_true, mask):
    mask = mask.unsqueeze(-1).expand_as(y_pred)
    err = torch.abs(y_pred - y_true)
    return err[mask].mean()


def test_trainer_fit_runs_for_3_epochs_with_validation(tmp_path):
    fleet = build_ready_fleet()

    train_keys = ["ESN_000", "ESN_001", "ESN_002", "ESN_003"]
    val_keys = ["ESN_004", "ESN_005"]

    fleet_train = {k: fleet[k] for k in train_keys}
    fleet_val = {k: fleet[k] for k in val_keys}

    train_dataset = EngineDataset(fleet_train)
    val_dataset = EngineDataset(fleet_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=engine_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=engine_collate_fn,
    )

    cfg = _load_cfg()
    model = build_model(cfg).to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=model.masked_mse_loss,
        metric_fns={"mae": masked_mae},
        scheduler=None,
        writer=None,
        config=TrainerConfig(
            epochs=3,
            device="cpu",
            validate_every=1,
            monitor="loss",
            monitor_mode="min",
            checkpoint_enabled=True,
            checkpoint_dir=str(ckpt_dir),
            checkpoint_save_best=True,
            checkpoint_save_last=False,
        ),
    )

    history = trainer.fit(train_loader, val_loader)

    assert "train_loss" in history
    assert "val_loss" in history
    assert len(history["train_loss"]) == 3
    assert len(history["val_loss"]) == 3

    assert all(torch.isfinite(torch.tensor(history["train_loss"])))
    assert all(torch.isfinite(torch.tensor(history["val_loss"])))

    assert (ckpt_dir / "best.pt").exists()


def test_trainer_evaluate_returns_metrics_dict():
    fleet = build_ready_fleet()
    fleet_test = {k: fleet[k] for k in ["ESN_000", "ESN_001"]}

    test_dataset = EngineDataset(fleet_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=engine_collate_fn,
    )

    cfg = _load_cfg()
    model = build_model(cfg).to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=model.masked_mse_loss,
        metric_fns={"mae": masked_mae},
        scheduler=None,
        writer=None,
        config=TrainerConfig(
            epochs=2,
            device="cpu",
        ),
    )

    logs = trainer.evaluate(test_loader)

    assert isinstance(logs, dict)
    assert "loss" in logs
    assert "mae" in logs
    assert torch.isfinite(torch.tensor(logs["loss"]))
    assert torch.isfinite(torch.tensor(logs["mae"]))


