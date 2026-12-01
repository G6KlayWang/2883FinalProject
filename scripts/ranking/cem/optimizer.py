"""Small fixed-shape cross-entropy-method optimizer for 25-action plans."""

from dataclasses import dataclass
from collections.abc import Callable

import numpy as np


POPULATION_SIZE = 256
ITERATIONS = 4
ELITE_COUNT = 32
STD_FLOOR = 0.05
ACTION_SEQUENCE_SHAPE = (25, 2)


@dataclass(frozen=True)
class CEMResult:
    mean: np.ndarray
    std: np.ndarray
    iteration_best_scores: tuple[float, ...]


def cem_search(
    score_candidates: Callable[[np.ndarray], np.ndarray],
    *,
    generator: np.random.Generator,
    initial_mean: np.ndarray,
    initial_std: np.ndarray,
    population: int = POPULATION_SIZE,
    iterations: int = ITERATIONS,
    elite_count: int = ELITE_COUNT,
    std_floor: float = STD_FLOOR,
) -> CEMResult:
    """Refit a diagonal Gaussian from the lowest-scoring candidate sequences."""
    mean = np.asarray(initial_mean, dtype=np.float64).copy()
    std = np.asarray(initial_std, dtype=np.float64).copy()
    if (
        mean.shape != ACTION_SEQUENCE_SHAPE
        or std.shape != ACTION_SEQUENCE_SHAPE
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
        or type(population) is not int
        or population < 2
        or type(iterations) is not int
        or iterations < 1
        or type(elite_count) is not int
        or not 1 <= elite_count < population
        or not np.isfinite(std_floor)
        or std_floor <= 0
    ):
        raise ValueError("Invalid fixed CEM dimensions or population settings")

    iteration_best_scores = []
    for _ in range(iterations):
        noise = generator.standard_normal((population, *ACTION_SEQUENCE_SHAPE))
        candidates = mean[None] + std[None] * noise
        scores = np.asarray(score_candidates(candidates), dtype=np.float64)
        if scores.shape != (population,) or not np.isfinite(scores).all():
            raise FloatingPointError(
                "CEM candidate scores must be finite (population,)"
            )
        selected = np.argsort(scores, kind="stable")[:elite_count]
        elites = candidates[selected]
        iteration_best_scores.append(float(scores[selected[0]]))
        mean = elites.mean(axis=0, dtype=np.float64)
        std = np.maximum(elites.std(axis=0, ddof=0), std_floor)

    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise FloatingPointError("CEM refit produced nonfinite parameters")
    return CEMResult(mean, std, tuple(iteration_best_scores))
