
import torch


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    optimizer_name = cfg.get("type", "AdamW")

    if not hasattr(torch.optim, optimizer_name):
        raise ValueError(
            f"Unsupported optimizer type: {optimizer_name}. "
            f"Available examples: Adam, AdamW, SGD, RMSprop."
        )

    optimizer_cls = getattr(torch.optim, optimizer_name)

    optimizer_kwargs = {
        k: v for k, v in cfg.items()
        if k != "type"
    }

    return optimizer_cls(
        model.parameters(),
        **optimizer_kwargs,
    )



def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Build a learning rate scheduler for the given optimizer based on the provided configuration.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer for which to create the scheduler.
        scheduler_cfg (dict): A dictionary containing scheduler configuration parameters.

    Returns:
        torch.optim.lr_scheduler._LRScheduler: The constructed learning rate scheduler.
    """
    scheduler_type = cfg.get("type", "StepLR")
    if not hasattr(torch.optim.lr_scheduler, scheduler_type):
        raise ValueError(
            f"Unsupported scheduler type: {scheduler_type}. "
            f"Available examples: StepLR, ExponentialLR, CosineAnnealingLR."
        )
    
    step_size = cfg.get("step_size", 10)
    gamma = cfg.get("gamma", 0.1)

    scheduler_cls = getattr(torch.optim.lr_scheduler, scheduler_type)

    scheduler_kwargs = {
        k: v for k, v in cfg.items()
        if k != "type"
    }
    return scheduler_cls(optimizer, **scheduler_kwargs)


def build_early_stopping(cfg: dict | None, trainer_cfg: TrainerConfig):
    if not cfg or not cfg.get("enabled", False):
        return None

    return EarlyStopping(
        monitor=trainer_cfg.monitor,
        mode=trainer_cfg.monitor_mode,
        patience=cfg["patience"],
        min_delta=cfg.get("min_delta", 0.0),
    )