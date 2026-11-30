"""Declared-window feature weighting diagnostics; never a feature normalizer/gate."""

import hashlib
import numpy as np
from scripts.encoders.artifacts import identity_digest


def window_weights(dataset) -> np.ndarray:
    weights = np.zeros(len(dataset.cache.ids), dtype=np.int64)
    for position, episode in enumerate(dataset.episodes):
        frames = (episode["length"] - 1) // 5 + 1
        start = dataset.row_offsets[position]
        difference = np.zeros(frames + 1, dtype=np.int64)
        starts = np.arange(0, max(0, frames - dataset.horizon), dataset.stride)
        np.add.at(difference, starts, 1)
        np.add.at(difference, starts + dataset.horizon + 1, -1)
        weights[start : start + frames] = np.cumsum(difference[:-1])
    return weights


def feature_statistics(
    dataset, *, seed: int = 20261129, projections: int = 128
) -> dict:
    weights = window_weights(dataset)
    total = int(weights.sum())
    if total < 2:
        raise ValueError("Window statistics require at least two token rows")
    dimension = dataset.features.shape[1]
    mean = np.zeros(dimension, dtype=np.float64)
    for start in range(0, len(weights), 4096):
        values = np.asarray(dataset.features[start : start + 4096], dtype=np.float64)
        mean += (values * weights[start : start + 4096, None]).sum(0)
    mean /= total
    generator = np.random.default_rng(seed)
    directions = generator.normal(size=(dimension, projections))
    directions /= np.linalg.norm(directions, axis=0)
    covariance = np.zeros((dimension, dimension), dtype=np.float64)
    m2 = np.zeros(dimension)
    m4 = np.zeros(dimension)
    p2 = np.zeros(projections)
    p4 = np.zeros(projections)
    for start in range(0, len(weights), 4096):
        centered = (
            np.asarray(dataset.features[start : start + 4096], dtype=np.float64) - mean
        )
        weight = weights[start : start + 4096, None]
        covariance += centered.T @ (centered * weight)
        m2 += (centered**2 * weight).sum(0)
        m4 += (centered**4 * weight).sum(0)
        projected = centered @ directions
        p2 += (projected**2 * weight).sum(0)
        p4 += (projected**4 * weight).sum(0)

    def kurtosis(second, fourth):
        return [
            float(f * total / s**2 - 3) if s > 0 else None
            for s, f in zip(second, fourth)
        ]

    return {
        "dataset_identity": dataset.identity,
        "dataset_identity_digest": identity_digest(dataset.identity),
        "scope": "complete declared windows equally weighted; not finite-run drop-last realization",
        "windows": len(dataset),
        "weighted_token_rows": total,
        "unique_feature_rows": int((weights > 0).sum()),
        "frame_weight_sha256": hashlib.sha256(
            weights.astype("<i8").tobytes()
        ).hexdigest(),
        "mean": mean.tolist(),
        "covariance_eigenvalues": np.linalg.eigvalsh(covariance / (total - 1)).tolist(),
        "covariance_estimator": "empirical repeated-row N-1; temporally correlated tokens",
        "coordinate_excess_kurtosis": kurtosis(m2, m4),
        "projection_excess_kurtosis": kurtosis(p2, p4),
        "projection_seed": seed,
        "projection_count": projections,
        "note": "Reporting only. Features unchanged; token0 action is normalized zero, excluded from scaler fit.",
    }
