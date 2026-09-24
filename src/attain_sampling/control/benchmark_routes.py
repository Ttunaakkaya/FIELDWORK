"""Synchronous target-line tracking for the pinned Multi-USV benchmark model.

Each robot receives one directed line, as in the existing ROS target_line adapter.
The LOS cross-track law and proportional heading feedback match the preserved
upstream callbacks at commit 79e77ce. The reference angle is rounded to Float32,
as it is on the ROS topic, before the heading controller consumes it. Commands
then pass through the joint native Euler gate.

This module does not run the upstream waypoint generator or choose line segments.
LOS extends a target line beyond its endpoints; the planner owns replacement
lines, and the gate owns explicit holds and boundary/separation stops. Synchronous
steps do not model ROS scheduling, stale messages, or planning delay.
"""

from __future__ import annotations

from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from attain_sampling.control.benchmark_gate import (
    BenchmarkGateResult,
    BenchmarkGateSettings,
    gate_benchmark_step,
)


def _finite_array(value: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain finite real numbers")
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite real numbers")
    return result


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive real number")
    if not isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be a finite positive real number")
    return float(value)


def native_route_step(
    positions: ArrayLike,
    headings: ArrayLike,
    paths: ArrayLike,
    settings: BenchmarkGateSettings,
    *,
    hold: bool = False,
    los_delta: float = 0.2,
    heading_gain: float = 10.0,
) -> BenchmarkGateResult:
    """Track one target line per robot and return the gated next native state.

    ``paths`` has shape (robots, 2, 2): each row contains distinct finite start
    and end coordinates. The start is the cross-track origin; it need not equal
    the current position. ``settings`` must match the downstream IdealAgent.

    Current headings may be unwrapped. Feedback uses their quaternion-equivalent
    yaw in [-pi, pi], then the upstream controller's single +/-2*pi correction.
    Returned headings retain the gate's unwrapped state. Inputs are not mutated.
    """
    los_delta = _positive_real(los_delta, "los_delta")
    heading_gain = _positive_real(heading_gain, "heading_gain")
    points = _finite_array(positions, "positions")
    angles = _finite_array(headings, "headings")
    lines = _finite_array(paths, "paths")
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("positions must have nonempty shape (robots, 2)")
    if angles.shape != (len(points),):
        raise ValueError("headings must match the robot count")
    if lines.shape != (len(points), 2, 2):
        raise ValueError("paths must have shape (robots, 2, 2)")
    if not isinstance(settings, BenchmarkGateSettings):
        raise ValueError("settings must be BenchmarkGateSettings")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            directions = lines[:, 1] - lines[:, 0]
            if np.any(np.all(directions == 0.0, axis=1)):
                raise ValueError("paths must contain distinct line endpoints")
            navigation_angles = np.arctan2(directions[:, 1], directions[:, 0])
            offset = points - lines[:, 0]
            cross_track = (
                -np.sin(navigation_angles) * offset[:, 0] + np.cos(navigation_angles) * offset[:, 1]
            )
            references = navigation_angles - np.arctan(cross_track / los_delta)
            references = references.astype(np.float32).astype(np.float64)
            yaw = np.arctan2(np.sin(angles), np.cos(angles))
            errors = references - yaw
            errors = np.where(
                errors > np.pi,
                errors - 2 * np.pi,
                np.where(errors < -np.pi, errors + 2 * np.pi, errors),
            )
            commands = np.column_stack(
                (np.full(len(points), settings.max_speed), heading_gain * errors)
            )
    except FloatingPointError as exc:
        raise ValueError("paths and feedback must be numerically representable") from exc
    return gate_benchmark_step(points, angles, commands, settings, hold=hold)
