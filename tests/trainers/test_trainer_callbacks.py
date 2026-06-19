import torch

from hi_extrapolation_model.trainers.callbacks import EarlyStopping
from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig
import hi_extrapolation_model.trainers.trainer as trainer_module


def test_trainer_early_stopping_patience_counts_validation_steps(monkeypatch):
    train_calls = []
    val_losses = iter([1.0, 1.1])

    def fake_train_one_epoch(**kwargs):
        train_calls.append(1)
        return {"loss": 0.5}

    def fake_evaluate_one_epoch(**kwargs):
        return {"loss": next(val_losses)}

    monkeypatch.setattr(trainer_module, "train_one_epoch", fake_train_one_epoch)
    monkeypatch.setattr(trainer_module, "evaluate_one_epoch", fake_evaluate_one_epoch)

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=lambda preds, targets, mask: torch.tensor(0.0),
        early_stopping=EarlyStopping(monitor="loss", mode="min", patience=1),
        config=TrainerConfig(
            epochs=5,
            device="cpu",
            validate_every=2,
            monitor="loss",
            monitor_mode="min",
        ),
    )

    history = trainer.fit(train_loader=[None], val_loader=[None])

    assert len(train_calls) == 4
    assert len(history["train_loss"]) == 4
    assert len(history["val_loss"]) == 2
    assert trainer.early_stopping.num_bad_steps == 1
    assert trainer.early_stopping.should_stop is True


def test_trainer_does_not_call_early_stopping_without_validation(monkeypatch):
    def fake_train_one_epoch(**kwargs):
        return {"loss": 0.5}

    def fail_if_called(**kwargs):
        raise AssertionError("validation should not run")

    class FailingCallback:
        def step(self, logs):
            raise AssertionError("early stopping should not run")

    monkeypatch.setattr(trainer_module, "train_one_epoch", fake_train_one_epoch)
    monkeypatch.setattr(trainer_module, "evaluate_one_epoch", fail_if_called)

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=lambda preds, targets, mask: torch.tensor(0.0),
        early_stopping=FailingCallback(),
        config=TrainerConfig(
            epochs=3,
            device="cpu",
            validate_every=1,
            monitor="loss",
        ),
    )

    history = trainer.fit(train_loader=[None], val_loader=None)

    assert len(history["train_loss"]) == 3
    assert history["val_loss"] == []
