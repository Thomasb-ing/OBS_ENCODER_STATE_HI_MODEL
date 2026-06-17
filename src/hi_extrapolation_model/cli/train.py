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

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter




from hi_extrapolation_model.utils.config_utils import build_run_paths,set_seed,import_from_string,load_yaml,maybe_add_project_src_to_path,print_config_summary,build_dataset



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--parent_exp_file", type=Path, required=True)

    args = parser.parse_args()
    
#    parser.add_argument(
#       "--config",
#        type=str,
#        required=True,
#        help="Chemin vers le fichier YAML de configuration",
#    )
#    args = parser.parse_args()

    cfg = load_yaml(str(args.parent_exp_file)+"/config.yaml")
    print(f"Configuration loaded from {args.parent_exp_file}/config.yaml")
    return 0

    if cfg["experiment"].get("detect_anomaly", False):
        torch.autograd.set_detect_anomaly(True)

    set_seed(cfg["experiment"].get("seed", 42))
    maybe_add_project_src_to_path(cfg)

    dataset_cls = import_from_string(cfg["imports"]["dataset_class"])
    model_cls = import_from_string(cfg["imports"]["model_class"])
    trainer_cls = import_from_string(cfg["imports"]["trainer_class"])

    path_tensorboard, path_best_model = build_run_paths(cfg)
    Path(path_tensorboard).mkdir(parents=True, exist_ok=True)
    Path(path_best_model).parent.mkdir(parents=True, exist_ok=True)

    print_config_summary(cfg, path_tensorboard, path_best_model)

    with open(cfg["fleet"]["train_fleet"], "rb") as f:
        train_fleet = pickle.load(f)
    with open(cfg["fleet"]["validation_fleet"], "rb") as f:
        validation_fleet = pickle.load(f)

    train_dataset = build_dataset(dataset_cls, train_fleet, cfg)
    valid_dataset = build_dataset(dataset_cls, validation_fleet, cfg)

    model_cfg = cfg["model"]
    features_cfg = cfg["features"]

    model = model_cls(
        predict_features=features_cfg["predict_features"],
        drop_features=features_cfg["drop_features"],
        D_in=model_cfg["D_in"],
        D_hidden=model_cfg["D_hidden"],
        D_hidden_attention=model_cfg["D_hidden_attention"],
        D_hidden_state=model_cfg["D_hidden_state"],
        nbComponents=model_cfg["nbComponents"],
        maxMemory=model_cfg["maxMemory"],
        RNN_type=model_cfg.get("RNN_type", "LSTM"),
        nbLSTM=model_cfg["nbLSTM"],
        gauss_or_not=model_cfg.get("gauss_or_not", False),
        L0_reg=model_cfg.get("L0_reg", False),
        engine_data_modif=model_cfg.get("engine_data_modif", False),
        linear_model=model_cfg.get("linear_model"),
        categorisation_etat=model_cfg.get("categorisation_etat"),
        rec_lstm_init=model_cfg.get("rec_lstm_init", 0),
        CNN=model_cfg.get("CNN"),
        oneMLP=model_cfg.get("oneMLP", False),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    writer = SummaryWriter(path_tensorboard)
    print("Début entraînement")

    trainer_cls.train_model(
        model=model,
        nb_epoch=cfg["training"]["epochs"],
        batch_size=cfg["training"]["batch_size"],
        train_dataset=train_dataset,
        test_dataset=valid_dataset,
        writer=writer,
        learning_rate=cfg["training"].get("learning_rate", 0.001),
        PATH_save_best_model=path_best_model,
    )
