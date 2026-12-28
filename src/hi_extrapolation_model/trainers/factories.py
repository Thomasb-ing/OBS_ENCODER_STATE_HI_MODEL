
import torch
import torch.nn as nn

from hi_extrapolation_model.trainers.losses import (
    DictionaryAlphaSmoothnessLoss,
    DictionaryAtomDiversityLoss,
    DictionaryDynamicsLoss,
    DictionaryMonotonicityLoss,
    DictionarySparsityLoss,
    DictionaryUsageBalanceLoss,
    LatentTransitionLoss,
    MaskedMSELoss,
    RULAuxiliaryLoss,
    TrainingObjective,
)

from .callbacks import EarlyStopping, TensorBoardLogger
from .metrics import METRICS
from .trainer import TrainerConfig


OPTIMIZER_ALIASES = {
    "adam": "Adam",
    "adamw": "AdamW",
    "sgd": "SGD",
    "rmsprop": "RMSprop",
}


SCHEDULER_ALIASES = {
    "step_lr": "StepLR",
    "exponential_lr": "ExponentialLR",
    "cosine": "CosineAnnealingLR",
    "cosine_annealing": "CosineAnnealingLR",
    "reduce_on_plateau": "ReduceLROnPlateau",
}

LOSS_REGISTRY = {
    "masked_mse": MaskedMSELoss,
    "rul_auxiliary": RULAuxiliaryLoss,
    "latent_transition": LatentTransitionLoss,
    "dictionary_dynamics": DictionaryDynamicsLoss,
    "dictionary_sparsity": DictionarySparsityLoss,
    "dictionary_atom_diversity": DictionaryAtomDiversityLoss,
    "dictionary_alpha_smoothness": DictionaryAlphaSmoothnessLoss,
    "dictionary_monotonicity": DictionaryMonotonicityLoss,
    "dictionary_usage_balance": DictionaryUsageBalanceLoss,
}
LOSS_ALIASES = {
    "mse": "masked_mse",
    "masked_mse_loss": "masked_mse",
    "rul": "rul_auxiliary",
    "rul_aux": "rul_auxiliary",
    "rul_auxiliary_loss": "rul_auxiliary",
    "transition": "latent_transition",
    "latent_transition_loss": "latent_transition",
    "dictionary_dynamics_loss": "dictionary_dynamics",
    "dict_dynamics": "dictionary_dynamics",
    "dictionary_sparsity_loss": "dictionary_sparsity",
    "dict_sparsity": "dictionary_sparsity",
    "dictionary_atom_diversity_loss": "dictionary_atom_diversity",
    "dict_atom_diversity": "dictionary_atom_diversity",
    "dictionary_alpha_smoothness_loss": "dictionary_alpha_smoothness",
    "dict_alpha_smoothness": "dictionary_alpha_smoothness",
    "dictionary_monotonicity_loss": "dictionary_monotonicity",
    "dict_monotonicity": "dictionary_monotonicity",
    "dictionary_usage_balance_loss": "dictionary_usage_balance",
    "dict_usage_balance": "dictionary_usage_balance",
    "usage_balance": "dictionary_usage_balance",
}


def _canonical_name(name: str, aliases: dict[str, str]) -> str:
    return aliases.get(name.lower(), name)


def _coerce_config_value(value):
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _get_params(cfg: dict, excluded_keys: set[str]) -> dict:
    if "params" in cfg:
        return {
            key: _coerce_config_value(value)
            for key, value in cfg["params"].items()
        }

    return {
        key: _coerce_config_value(value)
        for key, value in cfg.items()
        if key not in excluded_keys
    }


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    optimizer_name = _canonical_name(
        cfg.get("type") or cfg.get("name", "AdamW"),
        OPTIMIZER_ALIASES,
    )

    if not hasattr(torch.optim, optimizer_name):
        raise ValueError(
            f"Unsupported optimizer type: {optimizer_name}. "
            f"Available examples: Adam, AdamW, SGD, RMSprop."
        )

    optimizer_cls = getattr(torch.optim, optimizer_name)

    optimizer_kwargs = _get_params(cfg, excluded_keys={"type", "name", "params"})

    return optimizer_cls(
        model.parameters(),
        **optimizer_kwargs,
    )




# LOSS BUILDERS

def build_loss(cfg: dict) -> nn.Module:
    cfg = cfg or {}
    name = cfg.get("name", "masked_mse")
    name = _canonical_name(name, LOSS_ALIASES)

    if name not in LOSS_REGISTRY:
        raise ValueError(f"Unsupported loss: {name}. Available: {sorted(LOSS_REGISTRY)}")

    loss_cls = LOSS_REGISTRY[name]

    params = {
        key: _coerce_config_value(value)
        for key, value in cfg.get("params", {}).items()
    }

    for key in ["weight", "warmup_epochs", "rampup_epochs"]:
        if key in cfg:
            params[key] = _coerce_config_value(cfg[key])

    return loss_cls(**params)



def build_objective(cfg: dict | None) -> TrainingObjective:
    cfg = cfg or {}

    primary_cfg = cfg.get("primary", {"name": "masked_mse"})
    primary_loss = build_loss(primary_cfg)

    auxiliary_losses = {}

    for logical_name, aux_cfg in cfg.get("auxiliary", {}).items():
        if not aux_cfg or not aux_cfg.get("enabled", False):
            continue

        auxiliary_losses[logical_name] = build_loss(aux_cfg)

    return TrainingObjective(
        primary_loss=primary_loss,
        auxiliary_losses=auxiliary_losses,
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
    if not cfg or not cfg.get("enabled", False):
        return None
    
    scheduler_type = _canonical_name(
        cfg.get("type") or cfg.get("name", "StepLR"),
        SCHEDULER_ALIASES,
    )
    if not hasattr(torch.optim.lr_scheduler, scheduler_type):
        raise ValueError(
            f"Unsupported scheduler type: {scheduler_type}. "
            f"Available examples: StepLR, ExponentialLR, CosineAnnealingLR."
        )

    scheduler_cls = getattr(torch.optim.lr_scheduler, scheduler_type)

    scheduler_kwargs = _get_params(
        cfg,
        excluded_keys={"enabled", "type", "name", "params", "monitor", "interval"},
    )
    
    return scheduler_cls(optimizer, **scheduler_kwargs)




def build_metrics(metrics_cfg: list[str] | dict | None) -> dict[str, callable]:
    """
    Build a dictionary of metric functions based on the provided configuration.

    Args:
        metrics_cfg (list[str]): A list of metric names to be used during training.

    Returns:
        dict[str, callable]: A dictionary mapping metric names to their corresponding functions.
    """
    if metrics_cfg is None:
        return {}

    if isinstance(metrics_cfg, dict):
        metric_names = metrics_cfg.get("batch", [])
    else:
        metric_names = metrics_cfg

    metric_fns = {}
    for metric_name in metric_names:
        if metric_name in {"loss", "regularization_loss"}:
            raise ValueError(
                f"Metric '{metric_name}' is not a batch metric. "
                "Loss is computed by the trainer; regularization_loss should be "
                "implemented as a callback/model-level metric."
            )
        if metric_name not in METRICS:
            raise ValueError(
                f"Unsupported metric: {metric_name}. "
                f"Available batch metrics: {sorted(METRICS)}."
            )

        metric_fns[metric_name] = METRICS[metric_name]

    return metric_fns


# SECTION DES CALLBACKS
def build_early_stopping(cfg: dict | None, trainer_cfg: TrainerConfig):
    if not cfg or not cfg.get("enabled", False):
        return None

    return EarlyStopping(
        monitor=trainer_cfg.monitor,
        mode=trainer_cfg.monitor_mode,
        patience=cfg["patience"],
        min_delta=_coerce_config_value(cfg.get("min_delta", 0.0)),
    )

#


def build_tensorboard_logger(cfg: dict | None, trainer_cfg: TrainerConfig):
    if not cfg or not cfg.get("enabled", False):
        return None

    log_dir = cfg.get("dir")
    if log_dir is None:
        raise ValueError("tensorboard.dir must be set when tensorboard.enabled=True")

    return TensorBoardLogger(log_dir=log_dir)

#

def build_callbacks(cfg: dict, trainer_cfg: TrainerConfig):
    callbacks = []

    early_stopping = build_early_stopping(
        cfg.get("early_stopping"),
        trainer_cfg,
    )
    if early_stopping is not None:
        callbacks.append(early_stopping)


    tensorboard_logger=build_tensorboard_logger(
        cfg.get("tensorboard"),
        trainer_cfg,
    )
    if tensorboard_logger is not None:
        callbacks.append(tensorboard_logger)

    return callbacks


#
