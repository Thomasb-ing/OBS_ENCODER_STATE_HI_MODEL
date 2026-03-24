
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


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def import_from_string(path: str):
    module_name, attr_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_run_paths(cfg: dict[str, Any]) -> tuple[str, str]:
    exp_name = cfg["experiment"]["name"]
    predict_suffix = "_".join(cfg["features"]["predict_features"])
    date_str = datetime.now().strftime("%Y-%m-%d")

    tensorboard_root = cfg["paths"].get("tensorboard_root", "tensorboard/")
    model_output_dir = cfg["paths"]["model_output_dir"]

    path_tensorboard = os.path.join(
        tensorboard_root,
        f"{exp_name}_{predict_suffix}_{cfg['training']['epochs']}_{date_str}",
    )
    path_best_model = os.path.join(
        model_output_dir,
        f"{exp_name}_{predict_suffix}_{date_str}_best_model.pth",
    )
    return path_tensorboard, path_best_model


def maybe_add_project_src_to_path(cfg: dict[str, Any]) -> None:
    project_root = cfg["paths"]["project_root"]
    src_subdir = cfg["imports"].get("src_subdir", "src/")
    src_path = os.path.join(project_root, src_subdir)
    if src_path not in sys.path:
        sys.path.append(src_path)


def print_config_summary(cfg: dict[str, Any], path_tensorboard: str, path_best_model: str) -> None:
    print("-" * 98)
    print("Configuration de run")
    print("-" * 98)
    print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"TensorBoard : {path_tensorboard}")
    print(f"Best model : {path_best_model}")
    print("-" * 98)


def build_dataset(dataset_cls, fleet_dict, cfg: dict[str, Any]):
    features_cfg = cfg["features"]

    # Important: dans le fichier EngineDataLoader.py fourni ici,
    # EngineDataLoaderStatemodif n'accepte que (fleet_trajectories, predict_features, drop_features).
    # On n'injecte donc context_features que si la signature de ta branche locale l'accepte.
    try:
        return dataset_cls(
            fleet_dict,
            features_cfg["predict_features"],
            drop_features=features_cfg["drop_features"],
            context_features=features_cfg.get("context_features", []),
        )
    except TypeError:
        return dataset_cls(
            fleet_dict,
            features_cfg["predict_features"],
            drop_features=features_cfg["drop_features"],
        )