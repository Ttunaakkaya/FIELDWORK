"""Joint bounded-horizon adaptation for the two-robot native benchmark.

This ordinary planner has no mission-target input or failure warning. It minimizes
the fixed query grid's mean latent variance over a declared acquisition horizon,
then replans from actual observations when the mission owner requests another
decision. The owner must charge computation time and reject expired decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import cos, hypot, isfinite, pi, sin
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.gp.exact import ExactGP
from attain_sampling.planning.benchmark_recovery import BenchmarkLines, forecast_benchmark_routes


@dataclass(frozen=True, slots=True)
class BenchmarkAdaptiveDecision:
    chosen_paths: BenchmarkLines
    changed_robots: tuple[int, ...]
    active_mean_variance: float
    chosen_mean_variance: float
    improvement: float
    candidates_evaluated: int
    scoring_tick: int
    elapsed_seconds: float
    scope: str = "next_epoch_joint_native_lines_fixed_exact_gp_all_samples_received"


def _integer(value: object, name: str, *, lower: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")
    return int(value)


def _threshold(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or value < 0.0
    ):
        raise ValueError("minimum_improvement must be finite and nonnegative")
    return float(value)


def plan_benchmark_adaptive(
    gp: ExactGP,
    query_points: ArrayLike,
    positions: ArrayLike,
    headings: ArrayLike,
    paths: ArrayLike,
    *,
    current_tick: int,
    deadline_tick: int,
    sensing_ticks: int,
    settings: BenchmarkGateSettings,
    los_delta: float = 0.2,
    heading_gain: float = 10.0,
    minimum_improvement: float = 1e-6,
    fan_size: int = 8,
    lookahead_epochs: int = 1,
) -> BenchmarkAdaptiveDecision:
    """Rank all joint assignments of each robot's current line and compass fan.

    Eight directions give 81 assignments, including the active pair. Every pair
    is rolled through the native LOS/controller and joint motion gate before a
    joint GP covariance update; desired ray endpoints are never sample sites.
    Both robots may change line. Stable ties retain the first pair (active first).

    By default only the next absolute sensing epoch after ``current_tick`` is
    scored, preserving the historical method. ``lookahead_epochs`` may explicitly
    select two or three epochs of fixed-line continuation as a different ordinary
    planner profile. This is receding-horizon replanning, not a tree search over
    future actions. The horizon is clipped to the original deadline. If no
    acquisition remains, retain the current routes. No mission target is used.
    """
    started = perf_counter()
    current_tick = _integer(current_tick, "current_tick")
    deadline_tick = _integer(deadline_tick, "deadline_tick")
    sensing_ticks = _integer(sensing_ticks, "sensing_ticks", lower=1)
    fan_size = _integer(fan_size, "fan_size", lower=1)
    lookahead_epochs = _integer(lookahead_epochs, "lookahead_epochs", lower=1)
    minimum_improvement = _threshold(minimum_improvement)
    if current_tick > deadline_tick:
        raise ValueError("current_tick must not exceed deadline_tick")
    if fan_size > 8:
        raise ValueError("fan_size must not exceed the bounded budget of 8")
    if lookahead_epochs > 3:
        raise ValueError("lookahead_epochs must not exceed the bounded horizon of 3")
    if np.asarray(positions).shape != (2, 2):
        raise ValueError("Joint benchmark adaptation requires exactly two robots")
    next_epoch = (int(current_tick) // int(sensing_ticks) + 1) * int(sensing_ticks)
    scoring_tick = min(next_epoch + (lookahead_epochs - 1) * sensing_ticks, deadline_tick)

    def mean_variance(lines: ArrayLike) -> float:
        # The public rollout accepts a target only to annotate its margin. This
        # ordinary objective uses its variance alone and exposes no such margin.
        return forecast_benchmark_routes(
            gp,
            query_points,
            positions,
            headings,
            lines,
            current_tick=current_tick,
            deadline_tick=scoring_tick,
            sensing_ticks=sensing_ticks,
            target=0.0,
            settings=settings,
            los_delta=los_delta,
            heading_gain=heading_gain,
        ).mean_variance

    active_mean = mean_variance(paths)
    values = np.asarray(paths, dtype=float)
    active_lines: BenchmarkLines = tuple(
        ((float(line[0, 0]), float(line[0, 1])), (float(line[1, 0]), float(line[1, 1])))
        for line in values
    )
    best_mean, best_lines, evaluations = active_mean, active_lines, 1
    if next_epoch <= deadline_tick:
        xmin, xmax, ymin, ymax = settings.bounds
        length = max(
            hypot(xmax - xmin, ymax - ymin),
            settings.max_speed * settings.dt * (scoring_tick - current_tick),
            1.0,
        )
        if not isfinite(length):
            raise ValueError("Candidate route length must be numerically representable")
        choices = []
        for robot, (x, y) in enumerate(np.asarray(positions, dtype=float)):
            lines = [active_lines[robot]]
            for direction in range(int(fan_size)):
                angle = 2 * pi * direction / fan_size
                lines.append(
                    (
                        (float(x), float(y)),
                        (float(x + length * cos(angle)), float(y + length * sin(angle))),
                    )
                )
            choices.append(lines)
        for index, pair in enumerate(product(*choices)):
            if index == 0:
                continue
            score = mean_variance(pair)
            evaluations += 1
            if best_mean - score > 1e-12:
                best_mean, best_lines = score, pair
    improvement = active_mean - best_mean
    if improvement <= minimum_improvement:
        best_mean, best_lines, improvement = active_mean, active_lines, 0.0
    return BenchmarkAdaptiveDecision(
        chosen_paths=best_lines,
        changed_robots=tuple(
            robot for robot, line in enumerate(best_lines) if line != active_lines[robot]
        ),
        active_mean_variance=active_mean,
        chosen_mean_variance=best_mean,
        improvement=improvement,
        candidates_evaluated=evaluations,
        scoring_tick=scoring_tick,
        elapsed_seconds=perf_counter() - started,
        scope=(
            "next_epoch_joint_native_lines_fixed_exact_gp_all_samples_received"
            if lookahead_epochs == 1
            else f"{lookahead_epochs}_epoch_joint_native_lines_fixed_exact_gp_all_samples_received"
        ),
    )
