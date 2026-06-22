import numpy as np

from hi_extrapolation_model.dataset.engine_dataset import EngineDataset
from hi_extrapolation_model.dataset.factories import build_dataloader
from hi_extrapolation_model.dataset.sampler import AdaptiveLengthBucketBatchSampler


def _build_fleet(lengths):
    fleet = {}
    for idx, length in enumerate(lengths):
        fleet[f"ESN_{idx:03d}"] = {
            "x_full": np.zeros((length, 3), dtype=np.float32),
            "x_context": np.zeros((length, 2), dtype=np.float32),
            "y": np.zeros((length, 1), dtype=np.float32),
            "length": length,
        }
    return fleet


def test_build_dataloader_uses_adaptive_bucket_sampler_for_train_when_enabled():
    dataset = EngineDataset(_build_fleet([50, 10, 40, 20, 30]))
    loader = build_dataloader(
        dataset,
        {
            "batch_size": 2,
            "bucketing": {
                "enabled": True,
                "batches_per_bucket": 2,
                "drop_last": False,
            },
        },
        split="train",
    )

    assert isinstance(loader.batch_sampler, AdaptiveLengthBucketBatchSampler)
    assert loader.batch_sampler.batch_size == 2
    assert loader.batch_sampler.batches_per_bucket == 2

    batch = next(iter(loader))
    assert set(batch) == {"engine_ids", "x_full", "x_context", "y", "lengths", "mask"}
    assert batch["x_full"].shape[0] <= 2
    assert batch["mask"].shape == batch["x_full"].shape[:2]


def test_build_dataloader_keeps_eval_loader_deterministic_without_bucketing():
    dataset = EngineDataset(_build_fleet([50, 10, 40]))
    loader = build_dataloader(
        dataset,
        {
            "batch_size": 2,
            "bucketing": {
                "enabled": True,
                "batches_per_bucket": 2,
            },
        },
        split="valid",
    )

    assert not isinstance(loader.batch_sampler, AdaptiveLengthBucketBatchSampler)

    first_batch = next(iter(loader))
    assert first_batch["engine_ids"] == ["ESN_000", "ESN_001"]
    assert first_batch["lengths"].tolist() == [50, 10]
