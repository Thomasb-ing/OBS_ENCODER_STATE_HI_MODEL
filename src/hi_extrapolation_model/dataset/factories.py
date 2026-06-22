from torch.utils.data import DataLoader

from .collate import engine_collate_fn
from .sampler import AdaptiveLengthBucketBatchSampler


def build_dataloader(dataset, training_cfg: dict, split: str) -> DataLoader:
    batch_size = training_cfg["batch_size"]
    dataloader_cfg = training_cfg.get("dataloader", {})
    bucketing_cfg = training_cfg.get("bucketing", {})

    num_workers = dataloader_cfg.get("num_workers", 0)
    pin_memory = dataloader_cfg.get("pin_memory", False)
    drop_last = dataloader_cfg.get(
        "drop_last",
        bucketing_cfg.get("drop_last", training_cfg.get("drop_last", False)),
    )

    use_bucketing = _use_bucketing(training_cfg, split)

    if use_bucketing:
        batch_sampler = AdaptiveLengthBucketBatchSampler(
            lengths=dataset.lengths,
            batch_size=batch_size,
            shuffle=(split == "train"),
            drop_last=drop_last,
            batches_per_bucket=bucketing_cfg.get("batches_per_bucket", 20),
        )

        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=engine_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        drop_last=drop_last,
        collate_fn=engine_collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _use_bucketing(training_cfg: dict, split: str) -> bool:
    if split != "train":
        return False

    if "bucketing" in training_cfg:
        return training_cfg["bucketing"].get("enabled", False)

    return training_cfg.get("bucket_by_length", False)
