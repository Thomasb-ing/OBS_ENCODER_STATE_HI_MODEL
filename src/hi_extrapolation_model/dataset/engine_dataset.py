# ENGINEDATALOADER FOR BATCHING

import pandas as pd
from typing import Dict, List, Tuple


import torch
from torch.utils.data import Dataset


class EngineDataset(Dataset):
    def __init__(self, fleet_ready_dict):
        self.engine_ids = list(fleet_ready_dict.keys())
        self.data = fleet_ready_dict

    def __len__(self):
        return len(self.engine_ids)

    def __getitem__(self, idx):
        engine_id = self.engine_ids[idx]
        item = self.data[engine_id]

        return {
            "engine_id": engine_id,
            "x_full": torch.tensor(item["x_full"], dtype=torch.float32),
            "x_context": torch.tensor(item["x_context"], dtype=torch.float32),
            "y": torch.tensor(item["y"], dtype=torch.float32),
            "length": item["length"],
        }