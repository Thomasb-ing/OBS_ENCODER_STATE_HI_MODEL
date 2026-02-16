# EX-ENGINEDATALOADER






import torch
import pandas as pd
from typing import Dict, List, Tuple
from .base import BaseTimeSeriesDataset


class EngineDataset(BaseTimeSeriesDataset):
    """
    Dataset générique pour trajectoires moteur (multivariées longues)
    """

    def __init__(
        self,
        fleet_trajectories: Dict[str, pd.DataFrame],
        target_features: List[str],
        drop_features: List[str],
        min_length: int = 50,
        max_length: int | None = None,
    ):
        self.fleet = self._clean_fleet(fleet_trajectories, min_length, max_length)
        self.target_features = target_features    #y
        self.drop_features = drop_features        # engine feature (qui ne faut pas mettre dans le contexte de vol)
        self.engine_ids = list(self.fleet.keys()) # list des noms des moteurs

    def _clean_fleet(self, fleet, min_length, max_length):
        clean = {}
        for k, df in fleet.items():
            df = df.dropna()
            if len(df) < min_length:
                continue
            if max_length is not None and len(df) > max_length:
                df = df.iloc[:max_length]
            clean[k] = df
        return clean

    def __len__(self):
        return len(self.engine_ids)

    def __getitem__(self, idx: int):
        engine_id = self.engine_ids[idx]
        df = self.fleet[engine_id]

        y = torch.tensor(df[self.target_features].values, dtype=torch.float32)
        u = torch.tensor(
            df.drop(self.drop_features + self.target_features, axis=1).values,
            dtype=torch.float32,
        )
        x = torch.tensor(df.values, dtype=torch.float32)

        return {
        
            "inputs": x,
            "context": u,           # (T, D)
            "targets": y,          # (T, D_y)
            "length": x.shape[0],  # utile pour pack_padded_sequence
            "engine_id": engine_id,
        }