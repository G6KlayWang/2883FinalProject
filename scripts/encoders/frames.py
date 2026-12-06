import torch
from scripts.encoders.rng import keyed_seed


class BatchOrder:
    """Fresh seeded permutation per epoch; incomplete tail dropped, no duplicates."""

    def __init__(self, size: int, batch_size: int, seed: int):
        if size < batch_size or batch_size < 2:
            raise ValueError(
                "Population must contain a complete batch of at least two distinct frames"
            )
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.batches_per_epoch = size // batch_size
        self._epoch, self._permutation = None, None

    def indices(self, completed_updates: int) -> list[int]:
        if type(completed_updates) is not int or completed_updates < 0:
            raise ValueError("Completed updates must be a nonnegative integer")
        epoch, batch = divmod(completed_updates, self.batches_per_epoch)
        if epoch != self._epoch:
            generator = torch.Generator().manual_seed(
                keyed_seed(self.seed, "data", epoch)
            )
            self._permutation = torch.randperm(self.size, generator=generator).tolist()
            self._epoch = epoch
        start = batch * self.batch_size
        return self._permutation[start : start + self.batch_size]
