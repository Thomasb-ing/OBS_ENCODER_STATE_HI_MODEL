



class EarlyStopping:
    def __init__(
        self,
        monitor: str = "loss",
        mode: str = "min",
        patience: int = 10,
        min_delta: float = 0.0,
    ):
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.num_bad_steps = 0
        self.should_stop = False

    def step(self, logs: dict) -> bool:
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