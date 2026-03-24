# ENGINEDATALOADER FOR BATCHING

import torch
import pandas as pd
from typing import Dict, List, Tuple


class EngineDataset(torch.utils.data.Dataset):
    def __init__(self, fleet_dict, predict_features, drop_features):
        self.engine_ids = list(fleet_dict.keys())
        self.predict_features = predict_features
        self.drop_features = drop_features
        self.data = {}

        for engine_id, df in fleet_dict.items():
            df = df.sort_index().copy()

            x_full = df.to_numpy(dtype="float32")
            y = df[predict_features].to_numpy(dtype="float32")
            x_obs = df.drop(columns=drop_features + predict_features).to_numpy(dtype="float32")

            self.data[engine_id] = {
                "x_full": x_full,
                "x_obs": x_obs,
                "y": y,
                "length": len(df),
            }


    def __len__(self):
        return len(self.engine_ids)

    def __getitem__(self, idx):
        engine_id = self.engine_ids[idx]
        item = self.data[engine_id]
        return {
            "engine_id": engine_id,
            "x_full": torch.from_numpy(item["x_full"]), # ALL trajectory values
            "x_obs": torch.from_numpy(item["x_obs"]),   # context values
            "y": torch.from_numpy(item["y"]),           # prediction values
            "length": item["length"],
        }

