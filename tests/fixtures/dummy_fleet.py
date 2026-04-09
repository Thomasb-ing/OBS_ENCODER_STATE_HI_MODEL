
import pandas as pd
import numpy as np


def build_test_fleet_dict():
    rng = np.random.default_rng(42)

    def make_engine_df(n_rows, tail_sequence):
        return pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
            **{f"var_{i}": rng.normal(size=n_rows) for i in range(10)},
            "src_tl_num": tail_sequence,
        })

    return {
        "ESN_001": make_engine_df(12, ["TAIL_A"] * 5 + ["TAIL_B"] * 4 + ["TAIL_A"] * 3),
        "ESN_002": make_engine_df(10, ["TAIL_C"] * 6 + ["TAIL_D"] * 4),
    }