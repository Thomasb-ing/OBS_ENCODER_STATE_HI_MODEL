# ENGINEDATALOADER FOR BATCHING

import pandas as pd
from typing import Dict, List, Tuple


import torch
from torch.utils.data import Dataset


from torch.utils.data import Dataset
import torch


class EngineDataset(Dataset):
    def __init__(self, fleet_ready_dict):
        self.engine_ids = list(fleet_ready_dict.keys())
        self.data = fleet_ready_dict

        # utile pour sampler par longueur
        self.lengths = [self.data[engine_id]["length"] for engine_id in self.engine_ids]

        # optionnel mais conseillé: conversion une seule fois
        self.samples = []
        for engine_id in self.engine_ids:
            item = self.data[engine_id]
            self.samples.append(
                {
                    "engine_id": engine_id,
                    "x_full": torch.tensor(item["x_full"], dtype=torch.float32),
                    "x_context": torch.tensor(item["x_context"], dtype=torch.float32),
                    "y": torch.tensor(item["y"], dtype=torch.float32),
                    "length": item["length"],
                    **({"rul_eff": torch.tensor(item["rul_eff"], dtype=torch.float32)}
                       if "rul_eff" in item else {}),
                }
            )

    def __len__(self):
        return len(self.engine_ids)

    def __getitem__(self, idx):
        return self.samples[idx]

    def get_length(self, idx):
        return self.lengths[idx]
