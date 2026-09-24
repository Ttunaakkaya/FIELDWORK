"""Physical motion shared by mapping execution, previews, and candidate rollouts.

A rejected command raises ``ControlFailure`` without applying a fallback. This
module knows the scenario and motion model, never the GP belief or mission clock.
The caller supplies the physical tick and owns acceptance and measurement receipt.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from attain_sampling.control.qp import QPSettings, solve_tracking_qp
from attain_sampling.gp.protocol import FloatArray
from attain_sampling.random import indexed_normal
from attain_sampling.sim import usv
from attain_sampling.sim.mapping_config import MappingConfig, usv_turn_radius


def _reference_path(
    positions: FloatArray,
    headings: FloatArray,
    targets: FloatArray,
    steps: int,
    config: MappingConfig,
) -> list[FloatArray]:
    """Nominal geometric path to the commanded targets, one point per control step.

    Holonomic robots follow straight lines. The curvature USV follows its shortest
    forward path, so deviation triggers compare against a path it can actually fly.
    """
    if config.model != "usv_curvature":
        return [positions + (targets - positions) * offset / steps for offset in range(steps + 1)]
    fractions = np.arange(steps + 1) / steps
    radius = usv_turn_radius(config)
    per_robot = [
        usv.sample_point_path(
            positions[robot], float(headings[robot]), targets[robot], radius, fractions
        )
        for robot in range(len(positions))
    ]
    return [
        np.asarray([robot_path[offset] for robot_path in per_robot]) for offset in range(steps + 1)
    ]


def segment_min_separation(start: FloatArray, end: FloatArray) -> float:
    """Exact closest pair separation along simultaneous linear timestep segments.

    With fewer than two robots the minimum is positive infinity, the neutral value
    for internal constraint comparisons. Mapping artifacts serialize this absent
    pairwise measurement as null rather than a non-standard JSON infinity.
    """

    minimum = math.inf
    for i in range(len(start)):
        for j in range(i):
            relative = start[i] - start[j]
            velocity = (end[i] - start[i]) - (end[j] - start[j])
            speed2 = float(velocity @ velocity)
            fraction = float(np.clip(-(relative @ velocity) / speed2, 0, 1)) if speed2 else 0.0
            minimum = min(minimum, float(np.linalg.norm(relative + fraction * velocity)))
    return minimum


def safe_displacement(
    positions: FloatArray, displacement: FloatArray, config: MappingConfig
) -> tuple[FloatArray, bool, float]:
    """Common backtracking preserves segment separation and the rectangular bounds."""

    if segment_min_separation(positions, positions) < config.min_separation - 1e-9:
        raise ValueError("initial state violates minimum separation")
    extent = np.asarray(config.domain)
    if np.any(positions < 0) or np.any(positions > extent):
        raise ValueError("initial state lies outside domain")
    scale = 1.0
    for _ in range(25):
        proposed = positions + scale * displacement
        separation = segment_min_separation(positions, proposed)
        if (
            np.all(proposed >= 0)
            and np.all(proposed <= extent)
            and separation >= config.min_separation - 1e-10
        ):
            return proposed, scale < 1, separation
        scale *= 0.5
    return positions.copy(), True, segment_min_separation(positions, positions)


def _wrap(angles: FloatArray) -> FloatArray:
    return np.asarray((angles + np.pi) % (2 * np.pi) - np.pi, dtype=float)


class ControlFailure(RuntimeError):
    """A rejected command is never propagated or replaced by a hidden fallback."""

    def __init__(self, event: dict[str, Any]) -> None:
        self.event = event
        super().__init__(str(event.get("failure_reason") or event.get("status")))


def _advance(
    positions: FloatArray,
    headings: FloatArray,
    targets: FloatArray,
    config: MappingConfig,
    tick: int,
    *,
    disturbed: bool,
    control_events: list[dict[str, Any]] | None = None,
    phase: str = "preview",
    tracking_time_s: float | None = None,
    plan_id: str | None = None,
    duration_s: float | None = None,
) -> tuple[FloatArray, FloatArray, bool, float, FloatArray]:
    # A decision can replace a held command inside an original physical tick.
    # Keep its feedback horizon and innovation key, changing integration only.
    if duration_s is not None:
        if config.model != "holonomic" or config.controller != "filter":
            raise ValueError("fractional motion is defined only for holonomic/filter execution")
        if not math.isfinite(duration_s) or not 0 < duration_s <= config.dt:
            raise ValueError("duration must be positive and no longer than the physical tick")
    integration_dt = config.dt if duration_s is None else duration_s
    control_started = time.perf_counter()
    delta = targets - positions
    distance = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(distance[:, None], 1e-12)
    if tracking_time_s is not None and (
        not math.isfinite(tracking_time_s) or tracking_time_s < config.dt - 1e-10
    ):
        raise ValueError("tracking time must be finite and at least one control interval")
    # Timed DP requests arrival at the sampling deadline, not early arrival and
    # waiting. Feedback/QP can change this nominal geometric schedule.
    speed = np.minimum(config.max_speed, distance / (tracking_time_s or config.dt))
    innovations = np.zeros_like(positions)
    if disturbed and config.drift_strength:
        for robot in range(len(positions)):
            for axis in range(2):
                innovations[robot, axis] = indexed_normal(
                    config.seed, robot, tick, stream=f"motion-{axis}"
                )
    if config.model == "usv_curvature":
        return _advance_usv_curvature(
            positions,
            headings,
            targets,
            config,
            tick,
            innovations=innovations if disturbed else None,
            control_events=control_events,
            phase=phase,
            tracking_time_s=tracking_time_s,
            plan_id=plan_id,
            started=control_started,
        )
    if config.model == "usv":
        desired_heading = np.arctan2(delta[:, 1], delta[:, 0])
        desired_heading = np.where(distance > 1e-8, desired_heading, headings)
        yaw = _wrap(desired_heading - headings)
        yaw += config.drift_strength * innovations[:, 0] * config.dt
        yaw = np.clip(yaw, -config.max_turn_rate * config.dt, config.max_turn_rate * config.dt)
        next_headings = _wrap(headings + yaw)
        # Turn before advancing; reduce propulsion while pointing away from the goal.
        alignment = np.maximum(0, np.cos(_wrap(desired_heading - next_headings)))
        velocity = (
            speed[:, None]
            * alignment[:, None]
            * np.column_stack((np.cos(next_headings), np.sin(next_headings)))
        )
    else:
        velocity = speed[:, None] * direction + config.drift_strength * innovations
        velocity *= np.minimum(
            1.0, config.max_speed / np.maximum(np.linalg.norm(velocity, axis=1), 1e-12)
        )[:, None]
        next_headings = np.where(
            np.linalg.norm(velocity, axis=1) > 1e-10,
            np.arctan2(velocity[:, 1], velocity[:, 0]),
            headings,
        )
    requested_velocity = velocity.copy()
    if config.controller == "qp":
        result = solve_tracking_qp(
            positions,
            requested_velocity,
            domain=config.domain,
            max_speed=config.max_speed,
            min_separation=config.min_separation,
            dt=config.dt,
            settings=QPSettings(
                alpha=config.qp_alpha,
                polygon_sides=config.qp_polygon_sides,
                max_iter=config.qp_max_iter,
                acceptance_tol=config.qp_acceptance_tol,
            ),
        )
        event = {
            **result.log,
            "backend": "qp",
            "phase": phase,
            "plan_id": plan_id,
            "tracking_time_s": tracking_time_s,
            "tick": tick,
            "time_s": tick * config.dt,
            "success": result.success,
            "positions_before": positions.tolist(),
            "requested_velocity": requested_velocity.tolist(),
            "applied_velocity": None if result.velocity is None else result.velocity.tolist(),
            "wall_s": time.perf_counter() - control_started,
        }
        if control_events is not None:
            control_events.append(event)
        if not result.success or result.velocity is None:
            raise ControlFailure(event)
        velocity = result.velocity
        next_positions = positions + velocity * config.dt
        separation = segment_min_separation(positions, next_positions)
        intervention = bool(
            np.linalg.norm(velocity - requested_velocity) > config.qp_acceptance_tol
        )
        next_headings = np.where(
            np.linalg.norm(velocity, axis=1) > 1e-10,
            np.arctan2(velocity[:, 1], velocity[:, 0]),
            headings,
        )
    else:
        next_positions, intervention, separation = safe_displacement(
            positions, velocity * integration_dt, config
        )
        if control_events is not None:
            control_events.append(
                {
                    "backend": "filter",
                    "phase": phase,
                    "plan_id": plan_id,
                    "tracking_time_s": tracking_time_s,
                    "tick": tick,
                    "time_s": tick * config.dt,
                    "success": True,
                    "status": "backtracked" if intervention else "accepted",
                    "positions_before": positions.tolist(),
                    "requested_velocity": requested_velocity.tolist(),
                    "applied_velocity": ((next_positions - positions) / integration_dt).tolist(),
                    "wall_s": time.perf_counter() - control_started,
                    "solve_s": None,
                    "iterations": None,
                    "primal_residual": None,
                    "dual_residual": None,
                    "max_constraint_violation": None,
                    "segment_min_separation": separation,
                }
            )
    if duration_s is not None and control_events is not None:
        control_events[-1].update(
            start_time_s=tick * config.dt - duration_s,
            duration_s=duration_s,
            physical_dt_s=config.dt,
        )
    turn_rates = _wrap(next_headings - headings) / integration_dt
    return next_positions, next_headings, intervention, separation, turn_rates


def _advance_usv_curvature(
    positions: FloatArray,
    headings: FloatArray,
    targets: FloatArray,
    config: MappingConfig,
    tick: int,
    *,
    innovations: FloatArray | None,
    control_events: list[dict[str, Any]] | None,
    phase: str,
    tracking_time_s: float | None,
    plan_id: str | None,
    started: float,
) -> tuple[FloatArray, FloatArray, bool, float, FloatArray]:
    """Guidance plus the certified arc filter of :mod:`attain_sampling.sim.usv`.

    The disturbance is a yaw-rate tracking error of ``drift_strength`` rad/s at full
    speed, applied to the commanded curvature within the vehicle's authority and
    before the filter, exactly like the holonomic velocity-tracking disturbance.
    """
    radius = usv_turn_radius(config)
    speeds, curvatures, _ = usv.guidance(
        positions,
        headings,
        targets,
        radius=radius,
        max_speed=config.max_speed,
        dt=config.dt,
        tracking_time_s=tracking_time_s,
    )
    if innovations is not None and config.drift_strength:
        curvatures = np.clip(
            curvatures + config.drift_strength * innovations[:, 0] / config.max_speed,
            -1.0 / radius,
            1.0 / radius,
        )
    requested_end, _ = usv.integrate_arc(positions, headings, speeds * config.dt, curvatures)
    requested_velocity = (requested_end - positions) / config.dt
    event: dict[str, Any] = {
        "backend": "arc_filter",
        "phase": phase,
        "plan_id": plan_id,
        "tracking_time_s": tracking_time_s,
        "tick": tick,
        "time_s": tick * config.dt,
        "positions_before": positions.tolist(),
        "headings_before": headings.tolist(),
        "requested_velocity": requested_velocity.tolist(),
        "requested_speeds": speeds.tolist(),
        "requested_curvatures": curvatures.tolist(),
        "turn_radius_m": radius,
        "solve_s": None,
        "iterations": None,
        "primal_residual": None,
        "dual_residual": None,
        "max_constraint_violation": None,
    }
    try:
        step = usv.filter_step(
            positions,
            headings,
            speeds,
            curvatures,
            radius=radius,
            domain=config.domain,
            min_separation=config.min_separation,
            dt=config.dt,
        )
    except (ValueError, RuntimeError) as error:
        event.update(
            {
                "success": False,
                "status": "arc_filter_rejected_state",
                "failure_reason": f"{type(error).__name__}: {error}",
                "applied_velocity": None,
                "wall_s": time.perf_counter() - started,
            }
        )
        if control_events is not None:
            control_events.append(event)
        raise ControlFailure(event) from error
    next_positions = step.positions
    separation = segment_min_separation(positions, next_positions)
    event.update(
        {
            "success": True,
            "status": "modified" if step.intervention else "accepted",
            "applied_velocity": ((next_positions - positions) / config.dt).tolist(),
            "applied_speeds": step.speeds.tolist(),
            "applied_curvatures": step.curvatures.tolist(),
            "speed_scales": step.scales.tolist(),
            "loitering": step.loitering.tolist(),
            "certified_arc_separation": step.certified_separation,
            "segment_min_separation": separation,
            "wall_s": time.perf_counter() - started,
        }
    )
    if control_events is not None:
        control_events.append(event)
    turn_rates = _wrap(step.headings - headings) / config.dt
    return next_positions, step.headings, step.intervention, separation, turn_rates
