"""Synthetic primitives of the Kyle-Back observation system (Section 2.1): V and Brownian increments."""

from typing import Iterator

import numpy as np


def draw_prior_values(n_paths: int, mu: float, prior_var: float, rng: np.random.Generator) -> np.ndarray:
    """Draw the terminal asset value V ~ N(mu, Sigma_0), one value per path."""
    if n_paths <= 0 or prior_var <= 0:
        raise ValueError("n_paths and prior_var must be positive")
    return mu + np.sqrt(prior_var) * rng.standard_normal(n_paths)


def brownian_increments(
    n_paths: int, n_steps: int, dt: float, rng: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield n_steps pairs (dW^Y, dW^R) of independent Brownian increments with variance dt."""
    if n_steps <= 0 or dt <= 0:
        raise ValueError("n_steps and dt must be positive")
    scale = np.sqrt(dt)
    for _ in range(n_steps):
        xi = rng.standard_normal((2, n_paths))
        yield scale * xi[0], scale * xi[1]
