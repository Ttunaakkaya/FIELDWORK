"""Validated scenario configuration and initial geometry for independent mapping.

``MappingConfig`` remains available from ``sim.mapping``. This module owns scenario
invariants; it does not run a mission, receive measurements, or choose a route.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from attain_sampling.attainability.policy import PolicySettings
from attain_sampling.control.qp import QPSettings
from attain_sampling.gp.protocol import FloatArray
from attain_sampling.planning.timed_dp import DPSettings
from attain_sampling.sim import usv

METHODS = ("sweep", "greedy", "adaptive")
AVAILABLE_METHODS = (*METHODS, "dp", "p")
PLANNING_METHODS = ("dp", "p")
MODELS = ("holonomic", "usv", "usv_curvature")
# Timed planners need a heading-state planner for a nonholonomic model.
PLANNING_MODELS = ("holonomic", "usv_curvature")


@dataclass(frozen=True, slots=True)
class MappingConfig:
    """Small CPU-only mapping scenario; lengths in metres, times in seconds."""

    domain: tuple[float, float] = (60.0, 40.0)
    robot_count: int = 3
    duration_s: float = 90.0
    dt: float = 0.5
    sample_period_s: float = 5.0
    grid_shape: tuple[int, int] = (24, 16)
    seed: int = 7
    noise_std: float = 0.15
    dropout_prob: float = 0.0
    drift_strength: float = 0.0
    max_speed: float = 2.0
    min_separation: float = 2.0
    model: str = "holonomic"
    max_turn_rate: float = 0.45
    length_scale: float = 8.0
    signal_variance: float = 1.0
    controller: str = "filter"
    qp_alpha: float = 1.0
    qp_polygon_sides: int = 16
    qp_max_iter: int = 10000
    qp_acceptance_tol: float = 1e-7
    dp_horizon_steps: int = 4
    dp_grid_shape: tuple[int, int] = (9, 7)
    dp_travel_weight: float = 0.01
    dp_motion_primitives: bool = True
    p_controller_rollout: bool = True
    p_retain_plan: bool = True
    p_event_triggers: bool = True
    p_deviation_trigger_m: float = 1.5
    p_intervention_trigger_mps: float = 0.25
    p_switch_margin: float = 0.01
    p_max_rollout_candidates: int = 6
    target_mean_variance: float | None = None
    gp_backend: str = "exact"
    sogp_max_basis: int = 64
    sogp_novelty_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        positive = (
            self.duration_s,
            self.dt,
            self.sample_period_s,
            self.max_speed,
            self.min_separation,
            self.max_turn_rate,
            self.length_scale,
            self.signal_variance,
        )
        if any(not math.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("durations, motion bounds and kernel parameters must be finite > 0")
        if len(self.domain) != 2 or any(not math.isfinite(v) or v <= 0 for v in self.domain):
            raise ValueError("domain must contain two positive finite lengths")
        if (
            not isinstance(self.robot_count, int)
            or isinstance(self.robot_count, bool)
            or self.robot_count not in (1, 2, 3, 4)
        ):
            raise ValueError("robot_count must be 1, 2, 3 or 4")
        if len(self.grid_shape) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 2 for v in self.grid_shape
        ):
            raise ValueError("grid_shape must contain two integers >= 2")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and non-negative")
        if not math.isfinite(self.dropout_prob) or not 0 <= self.dropout_prob <= 1:
            raise ValueError("dropout_prob must lie in [0, 1]")
        if not math.isfinite(self.drift_strength) or self.drift_strength < 0:
            raise ValueError("drift_strength must be finite and non-negative")
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        if not isinstance(self.dp_motion_primitives, bool):
            raise ValueError("dp_motion_primitives must be a boolean")
        if self.controller not in ("filter", "qp"):
            raise ValueError("controller must be 'filter' or 'qp'")
        if self.controller == "qp" and self.model != "holonomic":
            raise ValueError("M1 QP supports holonomic robots only; USV uses the reference filter")
        QPSettings(
            alpha=self.qp_alpha,
            polygon_sides=self.qp_polygon_sides,
            max_iter=self.qp_max_iter,
            acceptance_tol=self.qp_acceptance_tol,
        )
        DPSettings(
            horizon_steps=self.dp_horizon_steps,
            grid_shape=self.dp_grid_shape,
            travel_weight=self.dp_travel_weight,
        )
        PolicySettings(
            controller_rollout=self.p_controller_rollout,
            retain_plan=self.p_retain_plan,
            event_triggers=self.p_event_triggers,
            deviation_trigger_m=self.p_deviation_trigger_m,
            intervention_trigger_mps=self.p_intervention_trigger_mps,
            switch_margin=self.p_switch_margin,
            max_rollout_candidates=self.p_max_rollout_candidates,
            target_mean_variance=self.target_mean_variance,
        )
        if self.gp_backend not in ("exact", "sogp"):
            raise ValueError("gp_backend must be 'exact' or 'sogp'")
        if (
            isinstance(self.sogp_max_basis, bool)
            or not isinstance(self.sogp_max_basis, int)
            or not 1 <= self.sogp_max_basis <= 512
        ):
            raise ValueError("sogp_max_basis must be an integer in [1, 512]")
        if (
            isinstance(self.sogp_novelty_tolerance, bool)
            or not math.isfinite(self.sogp_novelty_tolerance)
            or not 1e-12 <= self.sogp_novelty_tolerance < 1
        ):
            raise ValueError("sogp_novelty_tolerance must be finite in [1e-12, 1)")
        for duration in (self.duration_s, self.sample_period_s):
            if duration < self.dt or not math.isclose(
                duration / self.dt, round(duration / self.dt), abs_tol=1e-9
            ):
                raise ValueError("duration and sample period must be integer multiples of dt")
        if self.robot_count > 1 and self.domain[1] / self.robot_count < self.min_separation:
            raise ValueError("domain is too narrow for separated initial robot positions")
        if self.model == "usv_curvature":
            inset = _usv_inset(self)
            if min(self.domain) <= 2 * inset + 1.0:
                raise ValueError("domain is too small for the USV turning radius")
            starts = initial_positions(self)
            if (
                usv.loiter_assignment(
                    starts,
                    np.zeros(self.robot_count),
                    radius=usv_turn_radius(self),
                    domain=self.domain,
                    min_separation=self.min_separation,
                )
                is None
            ):
                raise ValueError(
                    "initial USV positions have no private loiter circles; "
                    "enlarge the domain or reduce robots"
                )


def usv_turn_radius(config: MappingConfig) -> float:
    """Minimum turning radius of the M7 curvature-limited USV."""
    return usv.turn_radius(config.max_speed, config.max_turn_rate)


def _usv_inset(config: MappingConfig) -> float:
    """Planning targets stay this far from the edge so a turning circle fits inside."""
    return usv_turn_radius(config) + 0.5


def initial_positions(config: MappingConfig) -> FloatArray:
    """Common start for every policy.

    The curvature USV starts a turning radius away from the left edge, in two staggered
    columns, so that every robot has a private loiter circle from the first step.
    A single robot uses the first column and the same fractional-height convention;
    the historical two-to-four-robot starts are unchanged.
    """
    ys = (np.arange(config.robot_count) + 0.35) * config.domain[1] / config.robot_count
    if config.model != "usv_curvature":
        xs = np.full(config.robot_count, min(3.0, config.domain[0] * 0.1))
        return np.column_stack((xs, ys))
    radius = usv_turn_radius(config)
    xs = radius + 1.0 + (np.arange(config.robot_count) % 2) * (2 * radius + config.min_separation)
    return np.column_stack((xs, ys))
