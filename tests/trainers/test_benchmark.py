import csv
from pathlib import Path

import torch
import yaml

from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig


class TinySequenceModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)

    def forward(self, batch):
        return {"preds": self.linear(batch["x_full"])}


def _make_batch(lengths):
    max_length = max(lengths)
    batch_size = len(lengths)
    x_full = torch.randn(batch_size, max_length, 2)
    y = torch.randn(batch_size, max_length, 1)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)
    mask = torch.arange(max_length).unsqueeze(0) < lengths_tensor.unsqueeze(1)
    return {
        "x_full": x_full,
        "x_context": x_full,
        "y": y,
        "lengths": lengths_tensor,
        "mask": mask,
        "engine_ids": [f"ESN_{idx:03d}" for idx in range(batch_size)],
    }


def _masked_mse(preds, targets, mask):
    mask = mask.unsqueeze(-1).expand_as(preds)
    return ((preds - targets) ** 2)[mask].mean()


def test_trainer_benchmark_writes_epoch_csv(tmp_path):
    model = TinySequenceModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    csv_path = tmp_path / "benchmark_epochs.csv"

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=_masked_mse,
        config=TrainerConfig(
            epochs=2,
            device="cpu",
            benchmark_enabled=True,
            benchmark_log_path=str(csv_path),
        ),
    )

    history = trainer.fit(
        train_loader=[
            _make_batch([3, 5]),
            _make_batch([4, 4]),
        ],
        val_loader=None,
    )

    assert len(history["train_loss"]) == 2
    assert csv_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert rows[0]["epoch"] == "1"
    assert float(rows[0]["time_epoch_sec"]) >= 0.0
    assert int(rows[0]["n_batches"]) == 2
    assert int(rows[0]["valid_steps"]) == 16
    assert int(rows[0]["padded_shape_steps"]) == 18
    assert int(rows[0]["padded_steps"]) == 2
    assert float(rows[0]["padding_ratio"]) == 2 / 18


def test_benchmark_configs_only_differ_on_bucket_activation_for_loader_policy():
    root = Path("runs") / "2026-06-19_BENCHMARK_VITESSE_TRAIN_BUCKETING"

    with (root / "classic" / "config.yaml").open("r", encoding="utf-8") as f:
        classic_cfg = yaml.safe_load(f)
    with (root / "adaptive_bucket" / "config.yaml").open("r", encoding="utf-8") as f:
        bucket_cfg = yaml.safe_load(f)

    assert classic_cfg["training"]["benchmark"]["enabled"] is True
    assert bucket_cfg["training"]["benchmark"]["enabled"] is True
    assert classic_cfg["training"]["bucketing"]["enabled"] is False
    assert bucket_cfg["training"]["bucketing"]["enabled"] is True
    assert classic_cfg["training"]["batch_size"] == bucket_cfg["training"]["batch_size"]
    assert classic_cfg["training"]["epochs"] == bucket_cfg["training"]["epochs"]
    assert classic_cfg["training"]["trainer"]["validate_every"] == 999999
    assert bucket_cfg["training"]["trainer"]["validate_every"] == 999999
    assert classic_cfg["training"]["early_stopping"]["enabled"] is False
    assert bucket_cfg["training"]["early_stopping"]["enabled"] is False
