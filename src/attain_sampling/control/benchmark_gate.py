"""Joint one-step command gate for the pinned benchmark's IdealAgent Euler model.

Translation uses the *old* heading; heading then changes by the requested yaw
rate clipped to +/- speed/r_min. This gate checks straight segments over that
single step. It is neither the project's holonomic QP nor its M7 arc controller,
and does not establish physical/hydrodynamic safety or research transfer.

A downstream adapter must own cmd_vel exclusively, with the upstream angle
controller remapped to proposed_cmd_vel. Clock synchronization, pose/command
freshness, deadline accounting and ROS execution are the adapter's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class BenchmarkGateSettings:
    """Native defaults; any override must match the downstream vehicle parameters."""

    bounds: tuple[float, float, float, float]
    min_separation: float
    dt: float = 0.1
    r_min: float = 0.2
    max_speed: float = 0.26

    def __post_init__(self) -> None:
        for name in ("min_separation", "dt", "r_min", "max_speed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite positive real number")
            if not isfinite(float(value)) or value <= 0.0:
                raise ValueError(f"{name} must be a finite positive real number")
            object.__setattr__(self, name, float(value))
        bounds = _finite_array(self.bounds, "bounds")
        if bounds.shape != (4,) or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
            raise ValueError("bounds must be increasing (xmin, xmax, ymin, ymax)")
        object.__setattr__(self, "bounds", tuple(float(value) for value in bounds))
        if not all(
            isfinite(value)
            for value in (
                self.dt * self.max_speed,
                self.max_speed / self.r_min,
                self.dt * (self.max_speed / self.r_min),
            )
        ):
            raise ValueError("Gate motion scales must be numerically representable")


@dataclass(frozen=True, slots=True)
class BenchmarkGateResult:
    applied_commands: tuple[tuple[float, float], ...]
    predicted_positions: tuple[tuple[float, float], ...]
    predicted_headings: tuple[float, ...]
    accepted: bool
    reason: str
    min_segment_separation: float | None


def _segment_minimum(
    points: NDArray[np.float64], displacement: NDArray[np.float64]
) -> float | None:
    closest = float("inf")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for first in range(len(points)):
                for second in range(first + 1, len(points)):
                    relative = points[first] - points[second]
                    change = displacement[first] - displacement[second]
                    length = hypot(float(change[0]), float(change[1]))
                    if not isfinite(length):
                        raise ValueError("Pair geometry must be numerically representable")
                    fraction = 0.0
                    if length > 0.0:
                        direction = change / length
                        along = -float(relative @ direction)
                        fraction = (
                            0.0 if along <= 0.0 else 1.0 if along >= length else along / length
                        )
                    gap = relative + fraction * change
                    distance = hypot(float(gap[0]), float(gap[1]))
                    if not isfinite(distance):
                        raise ValueError("Pair geometry must be numerically representable")
                    closest = min(closest, distance)
    except FloatingPointError as exc:
        raise ValueError("Pair geometry must be numerically representable") from exc
    return closest if len(points) > 1 else None


def _inside(points: NDArray[np.float64], settings: BenchmarkGateSettings) -> bool:
    xmin, xmax, ymin, ymax = settings.bounds
    return bool(np.all(points >= [xmin, ymin]) and np.all(points <= [xmax, ymax]))


def _finite_array(value: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain real numbers")
        result = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite real numbers")
    return result


def gate_benchmark_step(
    positions: ArrayLike,
    headings: ArrayLike,
    requested_twists: ArrayLike,
    settings: BenchmarkGateSettings,
    *,
    hold: bool = False,
) -> BenchmarkGateResult:
    """Validate current state, then accept the full joint request or hold every robot.

    Malformed/nonfinite data, speeds outside [0, max_speed], invalid settings or
    an initially infeasible state raise ValueError without a motion result. The
    caller must not execute a rejected request or treat the exception as recovery.
    Valid requests violating bounds or pair separation return an all-zero hold.
    ``hold=True`` requests that same stop after input and current-state validation.

    Returned headings are unwrapped theta+dt*applied_omega (compare ROS quaternion
    yaw modulo 2*pi). ``min_segment_separation`` describes the applied motion, not
    a rejected candidate, and is None for a single robot. Outputs are immutable
    value tuples; caller-owned inputs are never changed.
    """
    if type(hold) is not bool:
        raise ValueError("hold must be boolean")
    if not isinstance(settings, BenchmarkGateSettings):
        raise ValueError("settings must be BenchmarkGateSettings")
    points = _finite_array(positions, "positions")
    angles = _finite_array(headings, "headings")
    commands = _finite_array(requested_twists, "requested_twists")
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("positions must have nonempty shape (robots, 2)")
    if angles.shape != (len(points),) or commands.shape != points.shape:
        raise ValueError("headings and requested_twists must match the robot count")
    if np.any(commands[:, 0] < 0.0) or np.any(commands[:, 0] > settings.max_speed):
        raise ValueError("Requested forward speeds must be within [0, max_speed]")
    initial_minimum = _segment_minimum(points, np.zeros_like(points))
    if not _inside(points, settings) or (
        initial_minimum is not None and initial_minimum < settings.min_separation
    ):
        raise ValueError(
            "Initial state violates bounds or minimum separation; hold is not a repair"
        )
    if hold:
        commands[:] = 0.0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            limit = commands[:, 0] / settings.r_min
            commands[:, 1] = np.clip(commands[:, 1], -limit, limit)
            displacement = (
                settings.dt * commands[:, :1] * np.column_stack((np.cos(angles), np.sin(angles)))
            )
            predicted = points + displacement
            final_angles = angles + settings.dt * commands[:, 1]
    except FloatingPointError as exc:
        raise ValueError("Predicted motion must be numerically representable") from exc
    reason = "explicit_hold" if hold else "accepted"
    minimum = _segment_minimum(points, displacement)
    if not hold and not _inside(predicted, settings):
        reason = "boundary_hold"
    elif not hold and minimum is not None and minimum < settings.min_separation:
        reason = "separation_hold"
    if reason != "accepted":
        commands[:] = 0.0
        displacement[:] = 0.0
        predicted = points.copy()
        final_angles = angles.copy()
    return BenchmarkGateResult(
        applied_commands=tuple((float(v), float(w)) for v, w in commands),
        predicted_positions=tuple((float(x), float(y)) for x, y in predicted),
        predicted_headings=tuple(float(angle) for angle in final_angles),
        accepted=reason == "accepted",
        reason=reason,
        min_segment_separation=_segment_minimum(points, displacement),
    )
