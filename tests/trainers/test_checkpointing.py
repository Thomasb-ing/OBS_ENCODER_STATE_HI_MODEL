import torch

from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig
import hi_extrapolation_model.trainers.trainer as trainer_module


def _build_trainer(
    tmp_path,
    *,
    save_best=True,
    save_last=True,
    last_freq=None,
    save_epoch_snapshots=False,
):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    return Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=lambda preds, targets, mask: torch.tensor(0.0),
        config=TrainerConfig(
            epochs=2,
            device="cpu",
            validate_every=1,
            monitor="loss",
            monitor_mode="min",
            checkpoint_enabled=True,
            checkpoint_dir=str(tmp_path),
            checkpoint_save_best=save_best,
            checkpoint_save_last=save_last,
            checkpoint_save_epoch_snapshots=save_epoch_snapshots,
            last_freq=last_freq,
        ),
    )


def test_checkpoint_best_uses_trainer_config_checkpoint_dir(tmp_path):
    trainer = _build_trainer(tmp_path)

    trainer._maybe_save_best(epoch=1, val_logs={"loss": 1.0})

    assert (tmp_path / "best.pt").exists()


def test_checkpoint_last_is_saved_during_fit(tmp_path, monkeypatch):
    def fake_train_one_epoch(**kwargs):
        return {"loss": 0.5}

    monkeypatch.setattr(trainer_module, "train_one_epoch", fake_train_one_epoch)

    trainer = _build_trainer(tmp_path)
    trainer.fit(train_loader=[None], val_loader=None)

    assert (tmp_path / "last.pt").exists()


def test_checkpoint_epoch_snapshot_is_saved_when_enabled(tmp_path):
    trainer = _build_trainer(
        tmp_path,
        last_freq=2,
        save_epoch_snapshots=True,
    )

    trainer._maybe_save_last_checkpoint(epoch=2)

    assert (tmp_path / "last.pt").exists()
    assert (tmp_path / "epoch_0002.pt").exists()


def test_checkpoint_contains_training_state_metadata(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    trainer = _build_trainer(ckpt_dir)

    trainer._maybe_save_best(epoch=1, val_logs={"loss": 1.0})

    checkpoint = torch.load(ckpt_dir / "best.pt", map_location="cpu")
    assert checkpoint["epoch"] == 1
    assert checkpoint["best_score"] == 1.0
    assert checkpoint["monitor"] == "loss"
    assert checkpoint["monitor_mode"] == "min"
    assert "history" in checkpoint
    assert "config" in checkpoint
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "scheduler_state_dict" in checkpoint
