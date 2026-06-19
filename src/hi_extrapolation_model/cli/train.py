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
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader


from hi_extrapolation_model.utils.config_utils import load_yaml
from hi_extrapolation_model.dataset.pipeline import preprocess_fleet_frames
from hi_extrapolation_model.dataset.engine_dataset import EngineDataset
from hi_extrapolation_model.dataset.collate import engine_collate_fn
from hi_extrapolation_model.models.factories import build_model
from hi_extrapolation_model.trainers.trainer import Trainer, TrainerConfig
from hi_extrapolation_model.utils.device_utils import resolve_device
from hi_extrapolation_model.trainers.factories import build_optimizer,build_scheduler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--parent_exp_file", type=Path, required=True)

    args = parser.parse_args()
    cfg = OmegaConf.load(str(args.parent_exp_file)+"/config.yaml")
    cfg = OmegaConf.to_container(cfg, resolve=True)
#    cfg = load_yaml(str(args.parent_exp_file)+"/config.yaml")
    print(f"Configuration loaded from {args.parent_exp_file}/config.yaml")
    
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

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        collate_fn=engine_collate_fn,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=engine_collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=engine_collate_fn,
    )


    device = resolve_device(cfg["training"].get("device", "auto"))

    print(f"Using device: {device}")
    model = build_model(cfg).to(device)
    print('Model built :', model)

    from hi_extrapolation_model.trainers.factories import build_optimizer, build_scheduler,build_early_stopping

    trainer_cfg = TrainerConfig(
        epochs=cfg["training"]["epochs"],
        device=device,
        validate_every=cfg["training"]["trainer"]["validate_every"],
        monitor=cfg["training"]["trainer"].get("monitor", "loss"),
        monitor_mode=cfg["training"]["trainer"].get("monitor_mode", "min"),
    )


    optimizer = build_optimizer(model, cfg["training"]["optimizer"])
    
    scheduler = build_scheduler(
        optimizer,
        cfg["training"].get("scheduler"),
    )

    early_stopping = build_early_stopping(
        cfg["training"].get("early_stopping"),
        trainer_cfg,
    )

    # from hi_extrapolation_model.trainers.factories  import build_writer

    # writer = build_writer(cfg["training"].get("tensorboard"))
    
    
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=model.masked_mse_loss,
        scheduler=scheduler,
        writer=None,
        early_stopping=early_stopping,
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

