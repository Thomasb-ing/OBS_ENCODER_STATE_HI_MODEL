import math
import random
from torch.utils.data import Sampler


class LengthBucketBatchSampler(Sampler):
    def __init__(
        self,
        lengths,
        batch_size,
        shuffle=True,
        drop_last=False,
        bucket_size_multiplier=50,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.bucket_size = batch_size * bucket_size_multiplier

    def __iter__(self):
        indices = list(range(len(self.lengths)))

        if self.shuffle:
            random.shuffle(indices)

            buckets = [
                indices[i:i + self.bucket_size]
                for i in range(0, len(indices), self.bucket_size)
            ]

            batches = []
            for bucket in buckets:
                bucket.sort(key=lambda i: self.lengths[i])
                batches.extend(
                    bucket[i:i + self.batch_size]
                    for i in range(0, len(bucket), self.batch_size)
                )

            random.shuffle(batches)
        else:
            indices.sort(key=lambda i: self.lengths[i])
            batches = [
                indices[i:i + self.batch_size]
                for i in range(0, len(indices), self.batch_size)
            ]

        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]

        yield from batches





class AdaptiveLengthBucketBatchSampler(Sampler):
    """
    Cree des buckets depuis la distribution triee des longueurs.

    Chaque bucket contient environ batch_size * batches_per_bucket exemples.
    On obtient donc des intervalles de longueurs adaptes aux donnees: les zones
    denses ont des intervalles courts, les zones rares ont des intervalles plus
    larges. En training, le contenu des batchs change a chaque epoch grace au
    shuffle interne dans chaque bucket.
    """

    def __init__(
        self,
        lengths,
        batch_size,
        shuffle=True,
        drop_last=False,
        batches_per_bucket=20,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if batches_per_bucket <= 0:
            raise ValueError("batches_per_bucket must be > 0")

        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.batches_per_bucket = batches_per_bucket
        self.bucket_size = batch_size * batches_per_bucket

        self.buckets = self._build_buckets()
        self.bucket_boundaries = self._build_bucket_boundaries()

    def _build_buckets(self):
        indices = list(range(len(self.lengths)))
        indices.sort(key=lambda i: self.lengths[i])

        return [
            indices[i:i + self.bucket_size]
            for i in range(0, len(indices), self.bucket_size)
        ]

    def _build_bucket_boundaries(self):
        boundaries = []

        for bucket in self.buckets:
            if len(bucket) == 0:
                continue

            bucket_lengths = [self.lengths[i] for i in bucket]
            boundaries.append(
                {
                    "min_length": min(bucket_lengths),
                    "max_length": max(bucket_lengths),
                    "size": len(bucket),
                }
            )

        return boundaries

    def __iter__(self):
        batches = []

        for bucket in self.buckets:
            bucket_indices = list(bucket)

            if self.shuffle:
                random.shuffle(bucket_indices)

            bucket_batches = [
                bucket_indices[i:i + self.batch_size]
                for i in range(0, len(bucket_indices), self.batch_size)
            ]

            if self.drop_last:
                bucket_batches = [
                    batch for batch in bucket_batches
                    if len(batch) == self.batch_size
                ]

            batches.extend(bucket_batches)

        if self.shuffle:
            random.shuffle(batches)

        yield from batches

    def __len__(self):
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)