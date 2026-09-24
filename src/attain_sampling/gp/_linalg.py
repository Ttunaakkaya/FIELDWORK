"""Shared array validation and triangular solves for the two GP backends.

Posterior equations and regularization choices belong to each backend.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from attain_sampling.gp.protocol import FloatArray


def _points(value: FloatArray, name: str) -> FloatArray:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2)")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must contain only finite coordinates")
    return points


def _solve(factor: FloatArray, rhs: FloatArray, *, transpose: bool = False) -> FloatArray:
    return np.asarray(
        solve_triangular(factor, rhs, lower=True, trans="T" if transpose else "N"),
        dtype=np.float64,
    )
