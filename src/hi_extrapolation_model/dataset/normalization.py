# on fait la classe de normalization



from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


class FleetStandardizer:
    def __init__(self):
        self.columns = None
        self.mean_ = None
        self.std_ = None
        self.is_fitted = False

    def fit(self, fleet_dict, columns):
        self.columns = columns

        concat_df = pd.concat(
            [df[columns] for df in fleet_dict.values()],
            axis=0,
            ignore_index=True
        )
        
        self.mean_ = concat_df.mean()
        self.std_ = concat_df.std().replace(0.0, 1.0)
        self.is_fitted = True
        return self

    def transform_engine_dataframe(self, df):
        if not self.is_fitted:
            raise RuntimeError("Le normalizer doit être fitté avant transform.")

        df = df.copy()
        for col in self.columns:
            df[col] = (df[col] - self.mean_[col]) / self.std_[col]
        return df

    def transform_fleet(self, fleet_dict):
        return {
            engine_id: self.transform_engine_dataframe(df)
            for engine_id, df in fleet_dict.items()
        }
        
    def save(self, path):
        path = Path(path)
        payload = {
            "columns": self.columns,
            "mean_": self.mean_,
            "std_": self.std_,
            "is_fitted": self.is_fitted,
        }

        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path):
        path = Path(path)

        with open(path, "rb") as f:
            payload = pickle.load(f)

        obj = cls()
        obj.columns = payload["columns"]
        obj.mean_ = payload["mean_"]
        obj.std_ = payload["std_"]
        obj.is_fitted = payload["is_fitted"]
        return obj