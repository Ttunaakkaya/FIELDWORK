"""Shared input and bounded-search contracts for both independent DP planners.

The holonomic grid and curvature-primitive searches share settings, validation,
physical sample horizons, and deterministic team ordering. Their different state
spaces, recursions, feasibility checks, and candidate scoring stay in each planner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np

from attain_sampling.gp.protocol import FloatArray
from attain_sampling.planning.clock import remaining_sample_times

_GEOMETRY_TOLERANCE = 1e-7


def _real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return result


def _integer(value: Any, name: str, lower: int, upper: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if not lower <= result <= upper:
        raise ValueError(f"{name} must be between {lower} and {upper}")
    return result


@dataclass(frozen=True, slots=True)
class DPSettings:
    """Explicit search bounds; no hidden training or combinatorial team search."""

    horizon_steps: int = 4
    grid_shape: tuple[int, int] = (9, 7)
    travel_weight: float = 0.01
    include_greedy_candidates: bool = False

    def __post_init__(self) -> None:
        horizon = _integer(self.horizon_steps, "horizon_steps", 1, 16)
        if not isinstance(self.grid_shape, (tuple, list)) or len(self.grid_shape) != 2:
            raise ValueError("grid_shape must contain two integers")
        shape = tuple(_integer(size, "grid_shape entry", 2, 200) for size in self.grid_shape)
        if shape[0] * shape[1] > 400:
            raise ValueError("grid_shape must have at most 400 cells")
        weight = _real(self.travel_weight, "travel_weight")
        if not isinstance(self.include_greedy_candidates, bool):
            raise ValueError("include_greedy_candidates must be a boolean")
        object.__setattr__(self, "horizon_steps", horizon)
        object.__setattr__(self, "grid_shape", shape)
        object.__setattr__(self, "travel_weight", weight)


def _points(value: Any, name: str) -> FloatArray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real coordinates")
    result = np.asarray(raw, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 2 or not len(result):
        raise ValueError(f"{name} must have nonempty shape (n, 2)")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite coordinates")
    return result.copy()


def _sample_times(now: float, end: float, period: float, horizon: int) -> list[float]:
    """Global clock epochs only: an off-grid mission end is never a new sample.

    The enumeration itself lives in :mod:`attain_sampling.planning.clock` so the
    M4 remaining-mission budget reads exactly the same epochs as this horizon.
    """
    return remaining_sample_times(now, end, period, limit=horizon)


def _robot_orders(robot_count: int, plan_version: int) -> list[list[int]]:
    orders: list[list[int]] = []
    for rotation in (plan_version % robot_count, (plan_version + 1) % robot_count):
        forward = [(rotation + index) % robot_count for index in range(robot_count)]
        for order in (forward, forward[::-1]):
            if order not in orders:
                orders.append(order)
    return orders
