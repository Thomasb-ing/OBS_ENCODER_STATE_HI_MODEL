from __future__ import annotations

import argparse
import importlib
import os
import pickle
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
import numpy as np
import torch
import yaml


from hi_extrapolation_model.trainers.losses import TrainingObjective
from hi_extrapolation_model.utils.config_utils import load_yaml
from hi_extrapolation_model.dataset.pipeline import preprocess_fleet_frames
from hi_extrapolation_model.dataset.engine_dataset import EngineDataset
from hi_extrapolation_model.dataset.factories import build_dataloader
from hi_extrapolation_model.models.factories import build_model
from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig
from hi_extrapolation_model.utils.device_utils import resolve_device
from hi_extrapolation_model.trainers.factories import build_callbacks, build_objective,build_optimizer, build_scheduler,build_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--parent_exp_dir", type=Path, required=True)

    args = parser.parse_args()
    cfg = OmegaConf.load(str(args.parent_exp_dir)+"/config.yaml")
    cfg = OmegaConf.to_container(cfg, resolve=True)
#    cfg = load_yaml(str(args.parent_exp_dir)+"/config.yaml")
    print(f"Configuration loaded from {args.parent_exp_dir}/config.yaml")

    print('Chargement du dict de fleet')
    fleet_dict = pickle.load(open(cfg["fleet_no_process"]["fleet"],'rb'))
    print(f"Fleet dict loaded from {cfg['fleet_no_process']['fleet']}")

    print('Préparation des données')
    print('*****')
    fleet_train, fleet_valid, fleet_test = preprocess_fleet_frames(fleet_dict, cfg)
    print('*****')
    print('Données préparées')

    print('Construction des datasets')
    train_dataset = EngineDataset(fleet_train)
    print('*')
    valid_dataset = EngineDataset(fleet_valid)
    print('**')
    test_dataset = EngineDataset(fleet_test)
    print('***')
    print('Datasets construits')

    train_loader = build_dataloader(train_dataset, cfg["training"], split="train")
    valid_loader = build_dataloader(valid_dataset, cfg["training"], split="valid")
    test_loader = build_dataloader(test_dataset, cfg["training"], split="test")


    device = resolve_device(cfg["training"].get("device", "auto"))

    print(f"Using device: {device}")
    model = build_model(cfg).to(device)
    print('Model built :', model)


    benchmark_cfg = cfg["training"].get("benchmark", {})
    checkpoint_cfg = cfg["training"].get("checkpoint", {})

    trainer_cfg = TrainerConfig(
        epochs=cfg["training"]["epochs"],
        device=device,
        validate_every=cfg["training"]["trainer"]["validate_every"],
        monitor=cfg["training"]["trainer"].get("monitor", "loss"),
        checkpoint_enabled=checkpoint_cfg.get("enabled", False),
        checkpoint_dir=checkpoint_cfg.get("dir", None),
        checkpoint_save_best=checkpoint_cfg.get("save_best", True),
        checkpoint_save_last=checkpoint_cfg.get("save_last", True),
        checkpoint_save_epoch_snapshots=checkpoint_cfg.get("save_epoch_snapshots", False),
        last_freq=checkpoint_cfg.get("last_freq"),
        monitor_mode=cfg["training"]["trainer"].get("monitor_mode", "min"),
        benchmark_enabled=benchmark_cfg.get("enabled", False),
        benchmark_log_path=benchmark_cfg.get(
            "log_path",
            str(Path(cfg["paths"]["logs_dir"]) / "benchmark_epochs.csv"),
        ),
    )
    import torch.nn as nn
    
    objective = build_objective(
      cfg["training"].get("objective"),
    )
    
    trainable = torch.nn.ModuleList([model, objective])

    optimizer = build_optimizer(trainable, cfg["training"]["optimizer"])
    

    scheduler = build_scheduler(
        optimizer,
        cfg["training"].get("scheduler"),
    )

    metrics_fns = build_metrics(cfg["training"].get("metrics"))
    
    callbacks = build_callbacks(
        cfg["training"],
        trainer_cfg,
    )


    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        objective=objective,
        loss_fn=None,  # Loss is computed by the objective; loss_fn is not used directly
        metric_fns=metrics_fns,
        scheduler=scheduler,
        callbacks=callbacks,
        config=trainer_cfg,
    )
    

    # 8. Lancer l'entraînement
    trainer.fit(
        train_loader,
        valid_loader,
    )
    
    
    return 0


if __name__ == "__main__":
    main()
    print('END OF TRAINING')

