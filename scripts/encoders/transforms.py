"""Train-fitted C-only symmetric ZCA, persisted as part of the effective encoder."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scripts.encoders.measure import feature_matrix


@dataclass
class ZcaTransform:
    mean: np.ndarray
    matrix: np.ndarray

    def apply(self, features: np.ndarray) -> np.ndarray:
        values = torch.from_numpy(np.array(features, dtype=np.float32, copy=True))
        if values.shape[-1] != len(self.mean):
            raise ValueError("C-transform feature dimension mismatch")
        return (
            (values - torch.from_numpy(self.mean)) @ torch.from_numpy(self.matrix)
        ).numpy()

    def save(self, output, identity=None):
        path = Path(output)
        if path.suffix != ".npz":
            path.mkdir(parents=True, exist_ok=True)
            path = path / "transform.npz"
        if path.exists():
            raise FileExistsError(path)
        np.savez(path, mean=self.mean, matrix=self.matrix, fit_split="train")

    @classmethod
    def load(cls, path, identity=None):
        path = Path(path)
        if path.is_dir():
            path = path / "transform.npz"
        with np.load(path, allow_pickle=False) as values:
            mean, matrix = values["mean"].copy(), values["matrix"].copy()
            if "fit_split" in values and str(values["fit_split"]) != "train":
                raise ValueError("ZCA must be training-fitted")
        if (
            mean.shape != (128,)
            or matrix.shape != (128, 128)
            or not np.isfinite(mean).all()
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("ZCA requires finite128D mean/matrix")
        return cls(mean.astype(np.float32), matrix.astype(np.float32))


def fit_zca(
    features: np.ndarray, *, split: str, eigenvalue_floor: float
) -> ZcaTransform:
    if split != "train":
        raise ValueError("C-transform must be fitted on training features only")
    values = feature_matrix(features)
    mean = values.mean(0)
    centered = values - mean
    covariance = centered.T @ centered / (len(values) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    if eigenvalues.min() < eigenvalue_floor:
        raise ValueError(
            "C-transform raw covariance eigenvalue below eligibility floor"
        )
    matrix = (eigenvectors * eigenvalues.rsqrt()) @ eigenvectors.T
    return ZcaTransform(mean.float().numpy(), matrix.float().numpy())


class EffectiveEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, transform: ZcaTransform):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("feature_mean", torch.from_numpy(transform.mean.copy()))
        self.register_buffer("zca_matrix", torch.from_numpy(transform.matrix.copy()))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (self.encoder(images) - self.feature_mean) @ self.zca_matrix
