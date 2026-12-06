"""Compact episode-contained windows over the existing cached DF datasets."""

from dataclasses import dataclass

import numpy as np
import torch

from scripts.data.loader import FRAMESKIP, window_count


def teacher_forced_batch(e0: torch.Tensor, tokens: torch.Tensor):
    """Build aligned current features, outgoing actions and next-feature targets."""
    if not torch.is_tensor(e0):
        e0 = torch.as_tensor(e0, dtype=torch.float32)
    if not torch.is_tensor(tokens):
        tokens = torch.as_tensor(tokens, dtype=torch.float32)
    if e0.ndim == 1:
        e0 = e0.unsqueeze(0)
    if tokens.ndim == 2:
        tokens = tokens.unsqueeze(0)
    if e0.ndim != 2 or e0.shape[-1] != 128:
        raise ValueError("Initial feature must have shape (batch,128)")
    if tokens.shape != (e0.shape[0], 3, 138):
        raise ValueError(
            "LEWM teacher forcing expects three (10-action,128-feature) tokens"
        )
    features = torch.cat((e0[:, None, :], tokens[:, :-1, 10:]), dim=1)
    actions = tokens[:, :, :10]
    targets = tokens[:, :, 10:]
    return features, actions, targets


@dataclass
class PackedWindows:
    """Compact row indices; feature/action arrays are gathered in vectorized batches."""

    features: torch.Tensor
    actions: torch.Tensor
    feature_rows: torch.Tensor
    action_rows: torch.Tensor
    identity: dict

    def __len__(self) -> int:
        return self.feature_rows.shape[0]

    def to(self, device: torch.device | str) -> "PackedWindows":
        return PackedWindows(
            self.features.to(device),
            self.actions.to(device),
            self.feature_rows.to(device),
            self.action_rows.to(device),
            dict(self.identity),
        )

    def batch(self, indices: torch.Tensor | np.ndarray | list[int]):
        if not torch.is_tensor(indices):
            indices = torch.as_tensor(
                indices, dtype=torch.long, device=self.feature_rows.device
            )
        else:
            indices = indices.to(device=self.feature_rows.device, dtype=torch.long)
        if indices.ndim != 1 or indices.numel() == 0:
            raise ValueError("Batch indices must be a nonempty vector")
        if indices.device.type == "cpu" and (
            int(indices.min()) < 0 or int(indices.max()) >= len(self)
        ):
            raise IndexError("Packed window batch index out of range")
        feature_rows = self.feature_rows.index_select(0, indices)
        action_rows = self.action_rows.index_select(0, indices)
        window_features = self.features[feature_rows]
        actions = self.actions[action_rows]
        return window_features[:, :3], actions, window_features[:, 1:]


def pack_sequence_dataset(dataset) -> PackedWindows:
    """Validate horizon-3 lineage and precompute only compact per-window row IDs."""
    if (
        dataset.horizon != 3
        or dataset.stride != 1
        or dataset.split not in ("train", "validation")
    ):
        raise ValueError(
            "LEWM requires horizon-3 stride-1 train/validation SequenceDataset"
        )
    if dataset.cache.split != dataset.split:
        raise ValueError("SequenceDataset split and feature-cache identity disagree")
    if (
        dataset.features.dtype != np.float32
        or dataset.features.ndim != 2
        or dataset.features.shape[1] != 128
    ):
        raise ValueError("LEWM cached features must remain float32 128D")
    if (
        dataset.actions.dtype != np.float32
        or dataset.actions.ndim != 2
        or dataset.actions.shape[1] != 10
    ):
        raise ValueError("LEWM normalized outgoing actions must remain float32 10D")

    feature_parts = []
    action_parts = []
    offsets = np.arange(4, dtype=np.int64)
    for position, episode in enumerate(dataset.episodes):
        count = window_count(episode["length"], 3, 1)
        if count == 0:
            continue
        starts = np.arange(count, dtype=np.int64)
        feature_starts = dataset.row_offsets[position] + starts
        action_starts = dataset.action_offsets[position] + starts
        feature_parts.append(feature_starts[:, None] + offsets[None, :])
        action_parts.append(action_starts[:, None] + offsets[:3][None, :])
    feature_rows = np.concatenate(feature_parts, axis=0)
    action_rows = np.concatenate(action_parts, axis=0)
    if feature_rows.shape != (len(dataset), 4) or action_rows.shape != (
        len(dataset),
        3,
    ):
        raise ValueError("Packed window indices differ from SequenceDataset count")
    if feature_rows.max(initial=-1) >= len(dataset.features) or action_rows.max(
        initial=-1
    ) >= len(dataset.actions):
        raise ValueError("Packed window reaches outside its frozen cache/action arrays")

    return PackedWindows(
        features=torch.from_numpy(np.asarray(dataset.features)),
        actions=torch.from_numpy(np.asarray(dataset.actions)),
        feature_rows=torch.from_numpy(feature_rows),
        action_rows=torch.from_numpy(action_rows),
        identity=dict(dataset.identity),
    )


def verify_packed_alignment(dataset, packed: PackedWindows, indices: list[int]) -> None:
    """Compare vectorized production gathers with the reviewed SequenceDataset API."""
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Alignment check requires distinct window indices")
    for index in indices:
        sample = dataset[index]
        expected = teacher_forced_batch(
            torch.from_numpy(sample["e0"]), torch.from_numpy(sample["tokens"])
        )
        actual = packed.batch([index])
        for actual_tensor, expected_tensor in zip(actual, expected):
            if not torch.equal(actual_tensor.cpu(), expected_tensor.cpu()):
                raise ValueError(
                    f"Packed LEWM window differs from SequenceDataset at {index}"
                )
