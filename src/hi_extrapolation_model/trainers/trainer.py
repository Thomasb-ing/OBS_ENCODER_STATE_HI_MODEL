import csv
import torch
from pathlib import Path
from dataclasses import dataclass
from .loops import train_one_epoch,train_one_epoch_tbptt,train_one_epoch_debug_time, train_one_epoch_timed, evaluate_one_epoch
from .utils import save_checkpoint
from .losses import CallablePredictionLoss

@dataclass
class TrainerConfig:
    epochs: int
    device: str = "cuda"
    grad_clip_norm: float | None = None
    log_every: int = 10
    validate_every: int = 1
    # save_best_only: bool = True
    checkpoint_enabled: bool = False
    checkpoint_dir: str | None = None
    checkpoint_save_best: bool = True
    checkpoint_save_last: bool = True
    checkpoint_save_epoch_snapshots: bool = False
    last_freq: int | None = None
    monitor: str = "loss"                                # désigne une clé des logs de validation, par exemple "loss" ou "accuracy"
    monitor_mode: str = "min"
    use_tbptt: bool = False
    tbptt_chunk_len: int | None = None
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    benchmark_enabled: bool = False
    benchmark_log_path: str | None = None

class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        objective=None,
        loss_fn=None,
        metric_fns=None,
        scheduler=None,
        early_stopping=None,
        callbacks=None,
        config: TrainerConfig | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        if objective is None:
            if loss_fn is None:
                raise ValueError("Trainer requires either objective or loss_fn.")
            objective = CallablePredictionLoss(loss_fn)
        self.objective = objective
        self.metric_fns = metric_fns or {}
        self.scheduler = scheduler
        self.config = config or TrainerConfig(epochs=1)
        self.early_stopping = early_stopping
        self.callbacks = callbacks or []
        if early_stopping is not None:
            self.callbacks.append(early_stopping)
        self.should_stop = False
        self.device = self.config.device
        self.model.to(self.device)
        self.objective.to(self.device)

        self.best_score = None
        self.history = {
            "train_loss": [],
            "val_loss": [],
        }

    def fit(self, train_loader, val_loader=None):
        self.should_stop = False
        self._call_callbacks("on_train_begin")
        try:
            for epoch in range(1, self.config.epochs + 1):
                if self.config.use_tbptt:
                    train_logs=train_one_epoch_tbptt(
                    model=self.model,
                    loader=train_loader,
                    optimizer=self.optimizer,
                    objective=self.objective,
                    loss_fn=self.loss_fn,
                    metric_fns=self.metric_fns,
                        device=self.device,
                        chunk_len=self.config.tbptt_chunk_len,
                        grad_clip_norm=self.config.grad_clip_norm,
                        epoch=epoch,
                    )
                elif self.config.benchmark_enabled:
                    train_logs = train_one_epoch_timed(
                        model=self.model,
                        loader=train_loader,
                        optimizer=self.optimizer,
                        objective=self.objective,
                        loss_fn=self.loss_fn,
                        metric_fns=self.metric_fns,
                        device=self.device,
                        grad_clip_norm=self.config.grad_clip_norm,
                        epoch=epoch,
                    )
                else:
                    train_logs = train_one_epoch(
                        model=self.model,
                        loader=train_loader,
                        optimizer=self.optimizer,
                        objective=self.objective,
                        loss_fn=self.loss_fn,
                        metric_fns=self.metric_fns,
                        device=self.device,
                        grad_clip_norm=self.config.grad_clip_norm,
                        epoch=epoch,
                    )
                self._call_callbacks("on_epoch_end", epoch, train_logs)

                self.history["train_loss"].append(train_logs["loss"])
                self._maybe_write_benchmark_row(epoch, train_logs)

                val_logs = None
                if val_loader is not None and epoch % self.config.validate_every == 0:
                    val_logs = evaluate_one_epoch(
                        model=self.model,
                        loader=val_loader,
                        loss_fn=self.loss_fn,
                        metric_fns=self.metric_fns,
                        device=self.device,
                        objective=self.objective,
                        epoch=epoch,
                    )
                    self.history["val_loss"].append(val_logs["loss"])
                    self._maybe_save_best(epoch, val_logs)
                
                if val_logs is not None:
                    self._call_callbacks("on_validation_end", epoch, val_logs)
                self._step_scheduler(val_logs)
                self._maybe_save_last_checkpoint(epoch)
                
                if self.should_stop:
                    print(f"Training stopped at epoch: {epoch}")
                    break
                
        finally:
            self._call_callbacks("on_train_end") # on y ferme le Tensorboard par exemple (ou last checkpoint pour plus tard)
        return self.history

    def evaluate(self, loader):
        return evaluate_one_epoch(
            model=self.model,
            loader=loader,
            loss_fn=self.loss_fn,
            metric_fns=self.metric_fns,
            device=self.device,
            objective=self.objective,
        )




    def _call_callbacks(self, hook_name, *args):
        for callback in self.callbacks:
            hook = getattr(callback, hook_name, None)
            if hook is not None:
                hook(self, *args)
      #Ça permet ensuite d’appeler : self._call_callbacks("on_validation_end", epoch, val_logs)

    def _step_scheduler(self, val_logs):
        if self.scheduler is None:
            return

        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if val_logs is None:
                return
            self.scheduler.step(val_logs[self.config.monitor])
            return

        self.scheduler.step()

    def _maybe_save_best(self, epoch, val_logs):
        if self.config.checkpoint_enabled is False or not self.config.checkpoint_save_best:
            return
        
        if self.config.checkpoint_dir is None:
            # erreur
            raise ValueError("Checkpoint directory must be specified")

        score = val_logs[self.config.monitor]
        improved = False

        if self.best_score is None:
            improved = True
        elif self.config.monitor_mode == "min" and score < self.best_score:
            improved = True
        elif self.config.monitor_mode == "max" and score > self.best_score:
            improved = True

        if improved:
            self.best_score = score
            save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                objective=self.objective,
                best_score=self.best_score,
                monitor=self.config.monitor,
                monitor_mode=self.config.monitor_mode,
                history=self.history,
                config=self.config,
                path=f"{self.config.checkpoint_dir}/best.pt",
            )


    def _maybe_save_last_checkpoint(self, epoch):
        if self.config.checkpoint_enabled is False or not self.config.checkpoint_save_last:
            return
        
        if self.config.checkpoint_dir is None:
            # erreur
            raise ValueError("Checkpoint directory must be specified")

        should_save_periodic = self.config.last_freq is not None and epoch % self.config.last_freq == 0
        should_save_final = epoch == self.config.epochs

        if should_save_periodic or should_save_final:
            save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    objective=self.objective,
                    best_score=self.best_score,
                    monitor=self.config.monitor,
                    monitor_mode=self.config.monitor_mode,
                    history=self.history,
                    config=self.config,
                path=f"{self.config.checkpoint_dir}/last.pt",
            )

            if self.config.checkpoint_save_epoch_snapshots and should_save_periodic:
                save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        epoch=epoch,
                        objective=self.objective,
                        best_score=self.best_score,
                        monitor=self.config.monitor,
                        monitor_mode=self.config.monitor_mode,
                        history=self.history,
                        config=self.config,
                    path=f"{self.config.checkpoint_dir}/epoch_{epoch:04d}.pt",
                )
        return



    def _maybe_write_benchmark_row(self, epoch, train_logs):
        if not self.config.benchmark_enabled or self.config.benchmark_log_path is None:
            return

        path = Path(self.config.benchmark_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        row = {
            "epoch": epoch,
            "train_loss": train_logs.get("loss"),
            "time_data_sec": train_logs.get("time_data_sec"),
            "time_device_sec": train_logs.get("time_device_sec"),
            "time_forward_sec": train_logs.get("time_forward_sec"),
            "time_backward_sec": train_logs.get("time_backward_sec"),
            "time_optimizer_sec": train_logs.get("time_optimizer_sec"),
            "time_epoch_sec": train_logs.get("time_epoch_sec"),
            "n_batches": train_logs.get("n_batches"),
            "valid_steps": train_logs.get("valid_steps"),
            "padded_steps": train_logs.get("padded_steps"),
            "padded_shape_steps": train_logs.get("padded_shape_steps"),
            "padding_ratio": train_logs.get("padding_ratio"),
        }

        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

