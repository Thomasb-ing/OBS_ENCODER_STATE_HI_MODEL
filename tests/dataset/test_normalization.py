import numpy as np
import pandas as pd

from hi_extrapolation_model.dataset.normalization import FleetStandardizer


def test_fleet_standardizer_fit_matches_concat_statistics():
    fleet = {
        "engine_1": pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0],
                "b": [10.0, 11.0, 12.0],
            }
        ),
        "engine_2": pd.DataFrame(
            {
                "a": [4.0, 5.0],
                "b": [13.0, 14.0],
            }
        ),
    }
    columns = ["a", "b"]

    normalizer = FleetStandardizer().fit(fleet, columns=columns)
    concat_df = pd.concat([df[columns] for df in fleet.values()], ignore_index=True)

    pd.testing.assert_series_equal(normalizer.mean_, concat_df.mean())
    pd.testing.assert_series_equal(normalizer.std_, concat_df.std().replace(0.0, 1.0))


def test_fleet_standardizer_transform_keeps_zero_variance_column_finite():
    fleet = {
        "engine_1": pd.DataFrame({"a": [1.0, 1.0], "b": [2.0, 4.0]}),
        "engine_2": pd.DataFrame({"a": [1.0, 1.0], "b": [6.0, 8.0]}),
    }

    normalizer = FleetStandardizer().fit(fleet, columns=["a", "b"])
    transformed = normalizer.transform_fleet(fleet)

    assert normalizer.std_["a"] == 1.0
    assert np.isfinite(transformed["engine_1"][["a", "b"]].to_numpy()).all()
