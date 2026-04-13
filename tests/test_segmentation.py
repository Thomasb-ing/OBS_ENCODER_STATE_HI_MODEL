#%%
from hi_extrapolation_model.dataset.segmentation import (
    split_engine_dataframe_by_contiguous_tail,
)
from fixtures.dummy_fleet import build_test_fleet_dict
#%%


def test_split_engine_dataframe_by_contiguous_tail_with_fleet_dummy():
    fleet = build_test_fleet_dict()
    df = fleet["ESN_001"]

    cfg = {
        "preprocessing": {
            "tail_column": "src_tl_num",
        }
    }

    segments_dict, metadata_rows = split_engine_dataframe_by_contiguous_tail(
        engine_id="ESN_001",
        df=df,
        cfg=cfg,
    )

    assert isinstance(segments_dict, dict)
    assert isinstance(metadata_rows, list)

    # Dans fleet_dummy, ESN_001 est construit comme :
    # TAIL_A * 5 + TAIL_B * 4 + TAIL_A * 3
    assert len(segments_dict) == 3
    assert list(segments_dict.keys()) == ["ESN_001_0", "ESN_001_1", "ESN_001_2"]

    assert len(segments_dict["ESN_001_0"]) == 5
    assert len(segments_dict["ESN_001_1"]) == 4
    assert len(segments_dict["ESN_001_2"]) == 3

    assert segments_dict["ESN_001_0"]["src_tl_num"].nunique() == 1
    assert segments_dict["ESN_001_1"]["src_tl_num"].nunique() == 1
    assert segments_dict["ESN_001_2"]["src_tl_num"].nunique() == 1

    assert segments_dict["ESN_001_0"]["src_tl_num"].iloc[0] == "TAIL_A"
    assert segments_dict["ESN_001_1"]["src_tl_num"].iloc[0] == "TAIL_B"
    assert segments_dict["ESN_001_2"]["src_tl_num"].iloc[0] == "TAIL_A"

    assert len(metadata_rows) == 3
    assert metadata_rows[0]["segment_id"] == "ESN_001_0"
    assert metadata_rows[1]["segment_id"] == "ESN_001_1"
    assert metadata_rows[2]["segment_id"] == "ESN_001_2"