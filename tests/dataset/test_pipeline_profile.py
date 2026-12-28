import csv

import numpy as np
import pandas as pd

from hi_extrapolation_model.dataset.pipeline import preprocess_fleet_frames


def _make_engine(n_rows, tail):
    rng = np.random.default_rng(123)
    return pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
            "x1": rng.normal(size=n_rows),
            "x2": rng.normal(size=n_rows),
            "ctx": rng.normal(size=n_rows),
            "target": rng.normal(size=n_rows),
            "tail": [tail] * n_rows,
        }
    )


def test_preprocess_fleet_frames_writes_dataset_build_profile(tmp_path):
    fleet = {
        f"ESN_{idx:03d}": _make_engine(6, f"TAIL_{idx:03d}")
        for idx in range(10)
    }
    profile_path = tmp_path / "dataset_build_profile.csv"
    norm_path = tmp_path / "normalizer.pkl"
    cfg = {
        "features": {
            "all_features": ["x1", "x2", "ctx"],
            "context_features": ["ctx"],
            "predict_features": ["target"],
        },
        "preprocessing": {
            "features": ["time", "tail"],
            "type_col_all_feature": "float32",
            "min_length": 1,
            "max_length": 100,
            "split_by_contiguous_tail": True,
            "tail_column": "tail",
            "sort_by": "time",
        },
        "normalization": {
            "apply": True,
            "PATH_norm": str(norm_path),
        },
        "data_split": {
            "random_seed": 42,
            "train_ratio": 0.70,
            "valid_ratio": 0.15,
            "test_ratio": 0.15,
            "who": "by_entier_engine",
        },
        "dataset_build_profile": {
            "enabled": True,
            "path": str(profile_path),
        },
    }

    fleet_train, fleet_valid, fleet_test = preprocess_fleet_frames(fleet, cfg)

    assert fleet_train
    assert fleet_valid or fleet_test
    assert profile_path.exists()

    with profile_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    steps = {row["step"] for row in rows}
    assert "preprocess_and_segment_fleet" in steps
    assert "preprocess_engine" in steps
    assert "normalizer_fit" in steps
    assert "convert_train_to_arrays" in steps


def test_preprocess_fleet_frames_keeps_predefined_split(tmp_path):
    fleet = {
        "engine_train": _make_engine(6, "TAIL_A").assign(source_split="train"),
        "engine_valid": _make_engine(6, "TAIL_B").assign(source_split="valid"),
        "engine_test": _make_engine(6, "TAIL_C").assign(source_split="test"),
    }
    cfg = {
        "features": {
            "all_features": ["x1", "x2", "ctx"],
            "context_features": ["ctx"],
            "predict_features": ["target"],
        },
        "preprocessing": {
            "features": ["time", "tail", "source_split"],
            "type_col_all_feature": "float32",
            "min_length": 1,
            "max_length": 100,
            "split_by_contiguous_tail": False,
            "tail_column": "tail",
            "sort_by": "time",
        },
        "normalization": {
            "apply": True,
            "PATH_norm": str(tmp_path / "normalizer.pkl"),
        },
        "data_split": {
            "random_seed": 42,
            "who": "predefined",
            "split_column": "source_split",
            "split_values": {
                "train": "train",
                "valid": "valid",
                "test": "test",
            },
        },
    }

    fleet_train, fleet_valid, fleet_test = preprocess_fleet_frames(fleet, cfg)

    assert list(fleet_train) == ["engine_train"]
    assert list(fleet_valid) == ["engine_valid"]
    assert list(fleet_test) == ["engine_test"]
