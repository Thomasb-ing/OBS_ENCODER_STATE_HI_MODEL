import math
import random
from torch.utils.data import Sampler


class LengthBucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, shuffle=True, drop_last=False):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        indices = list(range(len(self.lengths)))

        # tri par longueur
        indices.sort(key=lambda i: self.lengths[i])

        # découpage en batches consécutifs
        batches = [
            indices[i:i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]

        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]

        # optionnel : mélanger l'ordre des batches, pas l'intérieur
        if self.shuffle:
            random.shuffle(batches)

        for batch in batches:
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)


from torch.utils.data import Sampler
import random
import math


class LengthBucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, shuffle=True, drop_last=False):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        indices.sort(key=lambda i: self.lengths[i])

        batches = [
            indices[i:i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]

        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]

        if self.shuffle:
            random.shuffle(batches)

        for batch in batches:
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)