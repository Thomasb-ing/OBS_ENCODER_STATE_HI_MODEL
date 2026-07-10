import torch

from hi_extrapolation_model.trainers.callbacks import TensorBoardLogger
from hi_extrapolation_model.trainers.factories import build_callbacks, build_tensorboard_logger
from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig
import hi_extrapolation_model.trainers.trainer as trainer_module


class FakeWriter:
    def __init__(self):
        self.scalars = []
        self.closed = False

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, value, step))

    def close(self):
        self.closed = True


def test_tensorboard_logger_writes_train_val_lr_and_best_score():
    writer = FakeWriter()
    logger = TensorBoardLogger(writer=writer)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=lambda preds, targets, mask: torch.tensor(0.0),
        config=TrainerConfig(epochs=1, device="cpu"),
    )
    trainer.best_score = 0.25

    logger.on_epoch_end(
        trainer,
        epoch=3,
        train_logs={"loss": 1.0, "masked_mae": 0.5, "non_scalar": object()},
    )
    logger.on_validation_end(
        trainer,
        epoch=3,
        val_logs={"loss": 0.8, "masked_mae": 0.4},
    )
    logger.on_train_end(trainer)

    assert ("train/loss", 1.0, 3) in writer.scalars
    assert ("train/masked_mae", 0.5, 3) in writer.scalars
    assert ("val/loss", 0.8, 3) in writer.scalars
    assert ("val/masked_mae", 0.4, 3) in writer.scalars
    assert ("lr/group_0", 0.1, 3) in writer.scalars
    assert ("checkpoint/best_score", 0.25, 3) in writer.scalars
    assert all(tag != "train/non_scalar" for tag, _, _ in writer.scalars)
    assert writer.closed is True


def test_tensorboard_logger_integrates_with_trainer_fit(monkeypatch):
    def fake_train_one_epoch(**kwargs):
        return {"loss": 1.0, "masked_mae": 0.5}

    def fake_evaluate_one_epoch(**kwargs):
        return {"loss": 0.8, "masked_mae": 0.4}

    monkeypatch.setattr(trainer_module, "train_one_epoch", fake_train_one_epoch)
    monkeypatch.setattr(trainer_module, "evaluate_one_epoch", fake_evaluate_one_epoch)

    writer = FakeWriter()
    logger = TensorBoardLogger(writer=writer)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=lambda preds, targets, mask: torch.tensor(0.0),
        callbacks=[logger],
        config=TrainerConfig(epochs=1, device="cpu", validate_every=1),
    )

    trainer.fit(train_loader=[None], val_loader=[None])

    assert ("train/loss", 1.0, 1) in writer.scalars
    assert ("train/masked_mae", 0.5, 1) in writer.scalars
    assert ("val/loss", 0.8, 1) in writer.scalars
    assert ("val/masked_mae", 0.4, 1) in writer.scalars
    assert ("lr/group_0", 0.1, 1) in writer.scalars
    assert writer.closed is True


def test_build_tensorboard_logger_returns_none_when_disabled():
    assert build_tensorboard_logger({"enabled": False}, TrainerConfig(epochs=1)) is None


def test_build_callbacks_adds_tensorboard_logger_when_enabled(tmp_path):
    callbacks = build_callbacks(
        {
            "early_stopping": {"enabled": False},
            "tensorboard": {
                "enabled": True,
                "dir": str(tmp_path),
            },
        },
        TrainerConfig(epochs=1),
    )

    assert len(callbacks) == 1
    assert isinstance(callbacks[0], TensorBoardLogger)
    callbacks[0].on_train_end(None)
