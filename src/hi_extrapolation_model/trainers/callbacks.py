


class Callback:
    def on_train_begin(self, trainer):
        pass

    def on_epoch_end(self, trainer, epoch, train_logs):
        pass

    def on_validation_end(self, trainer, epoch, val_logs):
        pass

    def on_train_end(self, trainer):
        pass

    def on_exception(self, trainer, exception):
        pass

class EarlyStopping(Callback):
    def __init__(
        self,
        monitor: str = "loss",
        mode: str = "min",
        patience: int = 10,                 # signifie : arrêter après 3 validations consécutives sans amélioration suffisante si validate_every=5 (du validation process), alors l’arrêt peut survenir après environ 3 * 5 = 15 epochs sans amélioration mesurée ;
        min_delta: float = 0.0,             # l’amélioration est définie par min_delta.
    ):
        # val init pour earlystop
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta

        # besoin pendant training
        self.best_score = None
        self.num_bad_steps = 0
        self.should_stop = False

    def step(self, logs: dict) -> bool:
        if logs is None:
          raise ValueError("EarlyStopping.step received logs=None.")

        if self.monitor not in logs:
            raise ValueError(
                f"Monitor key '{self.monitor}' not found in logs. "
                f"Available keys: {list(logs.keys())}."
          )
        score = logs[self.monitor]

        if self._is_improvement(score):
            self.best_score = score
            self.num_bad_steps = 0
        else:
            self.num_bad_steps += 1

        self.should_stop = (self.num_bad_steps >= self.patience)
        return self.should_stop

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True

        if self.mode == "min":
            return score < self.best_score - self.min_delta

        if self.mode == "max":
            return score > self.best_score + self.min_delta

        raise ValueError(f"Unknown early stopping mode: {self.mode}")

    def on_validation_end(self, trainer, epoch, val_logs):
        should_stop = self.step(val_logs)
        if should_stop:
            trainer.should_stop = True
            print(f"Early stopping at epoch {epoch}")




class TensorBoardLogger(Callback):
    def __init__(self, log_dir):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=log_dir)

    def on_epoch_end(self, trainer, epoch, train_logs):
        for name, value in train_logs.items():
            self.writer.add_scalar(f"train/{name}", value, epoch)

        for idx, group in enumerate(trainer.optimizer.param_groups):
            self.writer.add_scalar(f"lr/group_{idx}", group["lr"], epoch)

    def on_validation_end(self, trainer, epoch, val_logs):
        for name, value in val_logs.items():
            self.writer.add_scalar(f"val/{name}", value, epoch)

        if trainer.best_score is not None:
            self.writer.add_scalar("checkpoint/best_score", trainer.best_score, epoch)

    def on_train_end(self, trainer):
        self.writer.close()