from hi_extrapolation_model.dataset.sampler import AdaptiveLengthBucketBatchSampler


def test_adaptive_length_bucket_batch_sampler_groups_sorted_lengths_without_shuffle():
    lengths = [50, 10, 40, 20, 30]
    sampler = AdaptiveLengthBucketBatchSampler(
        lengths=lengths,
        batch_size=2,
        shuffle=False,
        drop_last=False,
        batches_per_bucket=2,
    )

    batches = list(sampler)

    assert batches == [[1, 3], [4, 2], [0]]
    assert len(sampler) == 3
    assert sampler.bucket_boundaries == [
        {"min_length": 10, "max_length": 40, "size": 4},
        {"min_length": 50, "max_length": 50, "size": 1},
    ]


def test_adaptive_length_bucket_batch_sampler_drop_last():
    sampler = AdaptiveLengthBucketBatchSampler(
        lengths=[10, 20, 30, 40, 50],
        batch_size=2,
        shuffle=False,
        drop_last=True,
        batches_per_bucket=20,
    )

    assert list(sampler) == [[0, 1], [2, 3]]
    assert len(sampler) == 2
