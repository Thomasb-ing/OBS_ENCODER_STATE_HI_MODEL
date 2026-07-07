



class EarlyStopping:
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



class ModelCheckpoint:
    def __init__(
        self,
        monitor: str = "loss",
        mode: str = "min",
        save_best_only: bool = True,
        checkpoint_dir: str | None = None,
    ):
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.checkpoint_dir = checkpoint_dir

        self.best_score = None

    def step(self, logs: dict, model) -> bool:
        if logs is None:
            raise ValueError("ModelCheckpoint.step received logs=None.")

        if self.monitor not in logs:
            raise ValueError(
                f"Monitor key '{self.monitor}' not found in logs. "
                f"Available keys: {list(logs.keys())}."
            )
        score = logs[self.monitor]

        if self._is_improvement(score):
            self.best_score = score
            if self.checkpoint_dir is not None:
                self._save_checkpoint(model)
            return True
        return False

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True

        if self.mode == "min":
            return score < self.best_score

        if self.mode == "max":
            return score > self.best_score

        raise ValueError(f"Unknown model checkpoint mode: {self.mode}")

    def _save_checkpoint(self, model):
        import os
        import torch

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.checkpoint_dir, "best_model.pth")
        torch.save(model.state_dict(), checkpoint_path)