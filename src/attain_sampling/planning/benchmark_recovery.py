"""Bounded route recovery under the benchmark's native vehicle and command gate.

These forecasts condition the fixed ExactGP on nominal locations along static
directed lines, with all remaining samples received. They do not predict the old
adaptive B2 continuation, actual field error, future disturbances, or late plan
activation. The mission owner must charge elapsed planning time and decide whether
a plan is still useful when it arrives.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, pi, sin
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike, NDArray

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.control.benchmark_routes import native_route_step
from attain_sampling.gp.exact import ExactGP

BenchmarkLines = tuple[tuple[tuple[float, float], tuple[float, float]], ...]


@dataclass(frozen=True, slots=True)
class BenchmarkRouteForecast:
    mean_variance: float
    max_variance: float
    target_margin: float
    sample_sites: tuple[tuple[float, float], ...]
    sample_ticks: tuple[int, ...]
    sample_robot_ids: tuple[int, ...]
    gate_holds: int
    scope: str = "native_static_lines_fixed_exact_gp_all_future_samples_received"


@dataclass(frozen=True, slots=True)
class BenchmarkRecoveryDecision:
    active_forecast: BenchmarkRouteForecast
    chosen_forecast: BenchmarkRouteForecast
    chosen_paths: BenchmarkLines
    changed_robot: int | None
    warning: bool
    improvement: float
    candidates_evaluated: int
    elapsed_seconds: float


def _tick(value: object, name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    if value < (1 if positive else 0):
        raise ValueError(f"{name} is outside its allowed range")
    return int(value)


def _nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number")
    if not isfinite(float(value)) or value < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def _query_points(value: ArrayLike) -> NDArray[np.float64]:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError("query_points must contain finite real coordinates")
    points = np.array(raw, dtype=np.float64, copy=True)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError("query_points must have nonempty shape (n, 2)")
    if not np.all(np.isfinite(points)):
        raise ValueError("query_points must contain finite real coordinates")
    return points


def forecast_benchmark_routes(
    gp: ExactGP,
    query_points: ArrayLike,
    positions: ArrayLike,
    headings: ArrayLike,
    paths: ArrayLike,
    *,
    current_tick: int,
    deadline_tick: int,
    sensing_ticks: int,
    target: float,
    settings: BenchmarkGateSettings,
    los_delta: float = 0.2,
    heading_gain: float = 10.0,
) -> BenchmarkRouteForecast:
    """Forecast latent variance at the original deadline without changing the GP.

    ``current_tick`` is the already-observed pose epoch. A future acquisition is
    made only at absolute positive multiples of ``sensing_ticks`` strictly after
    that epoch, up to and including the original deadline. Sites are flattened in
    tick order, then robot order; held robots still use their normal sensing slots.
    """
    if not isinstance(gp, ExactGP):
        raise ValueError("Native route forecasts require a fixed ExactGP")
    current = _tick(current_tick, "current_tick")
    deadline = _tick(deadline_tick, "deadline_tick")
    period = _tick(sensing_ticks, "sensing_ticks", positive=True)
    if current > deadline:
        raise ValueError("current_tick must not exceed deadline_tick")
    target = _nonnegative(target, "target")
    query = _query_points(query_points)
    # Validate paths, controller parameters and current feasibility even when no
    # future tick remains. An explicit hold leaves the supplied state unchanged.
    state = native_route_step(
        positions,
        headings,
        paths,
        settings,
        hold=True,
        los_delta=los_delta,
        heading_gain=heading_gain,
    )
    samples: list[tuple[float, float]] = []
    sample_ticks: list[int] = []
    robot_ids: list[int] = []
    holds = 0
    for tick in range(current + 1, deadline + 1):
        state = native_route_step(
            state.predicted_positions,
            state.predicted_headings,
            paths,
            settings,
            los_delta=los_delta,
            heading_gain=heading_gain,
        )
        holds += not state.accepted
        if tick % period == 0:
            samples.extend(state.predicted_positions)
            sample_ticks.extend([tick] * len(state.predicted_positions))
            robot_ids.extend(range(len(state.predicted_positions)))
    sites = np.asarray(samples, dtype=np.float64).reshape(-1, 2)
    variance = gp.fantasy_variance(query, sites)
    mean = float(np.mean(variance))
    return BenchmarkRouteForecast(
        mean_variance=mean,
        max_variance=float(np.max(variance)),
        target_margin=target - mean,
        sample_sites=tuple(samples),
        sample_ticks=tuple(sample_ticks),
        sample_robot_ids=tuple(robot_ids),
        gate_holds=holds,
    )


def _frozen_lines(paths: ArrayLike) -> BenchmarkLines:
    values = np.asarray(paths, dtype=np.float64)
    return tuple(
        ((float(line[0, 0]), float(line[0, 1])), (float(line[1, 0]), float(line[1, 1])))
        for line in values
    )


def plan_benchmark_recovery(
    gp: ExactGP,
    query_points: ArrayLike,
    positions: ArrayLike,
    headings: ArrayLike,
    paths: ArrayLike,
    *,
    current_tick: int,
    deadline_tick: int,
    sensing_ticks: int,
    target: float,
    settings: BenchmarkGateSettings,
    los_delta: float = 0.2,
    heading_gain: float = 10.0,
    minimum_improvement: float = 1e-8,
    fan_size: int = 8,
) -> BenchmarkRecoveryDecision:
    """Compare the active lines with a small fan of one-robot route changes.

    Compass rays begin at the snapshot's actual position. They do not instantly
    rotate the vehicle; the native controller and gate predict every intervening
    turn. Ray endpoints can extend outside the operating domain: like upstream
    LOS they define a directed line, while the gate enforces the domain bounds.

    At most ``1 + fan_size * robot_count`` continuations are evaluated; the fan
    is limited to 16 directions. Equal scores retain the active plan, and a route
    is proposed only if its mean-variance reduction exceeds the supplied minimum.
    ``warning`` refers exclusively to the active static-line forecast's margin;
    callers may use it to gate intervention. The elapsed time includes the full
    decision but does not itself advance a simulation clock.
    """
    started = perf_counter()
    threshold = _nonnegative(minimum_improvement, "minimum_improvement")
    directions = _tick(fan_size, "fan_size", positive=True)
    if directions > 16:
        raise ValueError("fan_size must not exceed the bounded budget of 16")

    def forecast(lines: ArrayLike) -> BenchmarkRouteForecast:
        return forecast_benchmark_routes(
            gp,
            query_points,
            positions,
            headings,
            lines,
            current_tick=current_tick,
            deadline_tick=deadline_tick,
            sensing_ticks=sensing_ticks,
            target=target,
            settings=settings,
            los_delta=los_delta,
            heading_gain=heading_gain,
        )

    active = forecast(paths)
    active_lines = _frozen_lines(paths)
    best = active
    best_lines = active_lines
    changed_robot: int | None = None
    evaluations = 1
    xmin, xmax, ymin, ymax = settings.bounds
    length = max(
        hypot(xmax - xmin, ymax - ymin),
        settings.max_speed * settings.dt * (deadline_tick - current_tick),
        1.0,
    )
    if not isfinite(length):
        raise ValueError("Candidate route length must be numerically representable")
    points = np.asarray(positions, dtype=np.float64)
    for robot, (x, y) in enumerate(points):
        for direction in range(directions):
            angle = 2.0 * pi * direction / directions
            lines = list(active_lines)
            lines[robot] = (
                (float(x), float(y)),
                (float(x + length * cos(angle)), float(y + length * sin(angle))),
            )
            candidate_lines = tuple(lines)
            candidate = forecast(candidate_lines)
            evaluations += 1
            # A tiny absolute tolerance prevents float roundoff from switching
            # otherwise equivalent lines and keeps candidate order deterministic.
            if best.mean_variance - candidate.mean_variance > 1e-12:
                best, best_lines, changed_robot = candidate, candidate_lines, robot
    improvement = active.mean_variance - best.mean_variance
    if improvement <= threshold:
        best, best_lines, changed_robot, improvement = active, active_lines, None, 0.0
    return BenchmarkRecoveryDecision(
        active_forecast=active,
        chosen_forecast=best,
        chosen_paths=best_lines,
        changed_robot=changed_robot,
        warning=active.target_margin < 0.0,
        improvement=improvement,
        candidates_evaluated=evaluations,
        elapsed_seconds=perf_counter() - started,
    )
