"""Private bounded native-action search with nominal B2 tails.

This module receives only the current ExactGP, poses, public configuration and
query coordinates. It never receives mission truth, receipts or a disturbance
schedule. Scores assume immediate nominal future actions; delayed execution is owned separately.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

import numpy as np

from attain_sampling.gp.exact import ExactGP
from attain_sampling.gp.protocol import FloatArray
from attain_sampling.sim import mapping
from attain_sampling.sim.mapping_config import MappingConfig

TIE_EPS = 1e-12
COUNTER_SCOPE = (
    "Actual entries to GP update/predict/posterior_covariance/fantasy methods, "
    "successful Cholesky factorizations and cache rebuilds on private copies; "
    "not floating-point operations or equivalent triangular-solve counts."
)


@dataclass
class ForecastState:
    gp: ExactGP
    positions: FloatArray
    headings: FloatArray
    tick: int
    query: FloatArray
    config: MappingConfig


class _CountedGP(ExactGP):
    """Private-copy instrumentation; all numerical work stays in actual ExactGP."""

    counts: dict[str, int]

    def update(self, x: Any, y: Any) -> Any:
        self.counts["gp_updates"] += 1
        return super().update(x, y)

    def predict(self, x: Any, *, variance: Any) -> Any:
        self.counts["predictions"] += 1
        return super().predict(x, variance=variance)

    def posterior_covariance(self, a: Any, b: Any = None) -> Any:
        self.counts["posterior_covariance"] += 1
        return super().posterior_covariance(a, b)

    def fantasy_variance(self, query: Any, samples: Any) -> Any:
        self.counts["fantasy"] += 1
        return super().fantasy_variance(query, samples)

    def _cholesky(self, covariance: Any) -> Any:
        factor = super()._cholesky(covariance)
        self.counts["cholesky"] += 1
        return factor

    def _ensure_cache(self) -> Any:
        rebuilding = self._factor is None or self._alpha is None
        value = super()._ensure_cache()
        if rebuilding:
            self.counts["cache_rebuilds"] += 1
        return value


def _private_gp(source: ExactGP) -> _CountedGP:
    gp = _CountedGP.__new__(_CountedGP)
    gp.__dict__ = deepcopy(source.__dict__)
    gp.counts = dict.fromkeys(
        (
            "gp_updates",
            "predictions",
            "posterior_covariance",
            "fantasy",
            "cholesky",
            "cache_rebuilds",
        ),
        0,
    )
    return gp


def _config(state: ForecastState) -> MappingConfig:
    config = state.config
    assert isinstance(state.gp, ExactGP) and config.gp_backend == "exact"
    assert config.model == "holonomic" and config.robot_count == 2
    assert (config.duration_s, config.dt, config.sample_period_s) == (20.0, 0.5, 2.0)
    assert state.tick % 4 == 0 and 0 <= state.tick <= 40
    assert np.asarray(state.positions).shape == (2, 2)
    assert np.asarray(state.headings).shape == (2,)
    return replace(config, drift_strength=0.0, dropout_prob=0.0, seed=0)


def _build_actions(state: ForecastState) -> tuple[list[FloatArray], dict[str, int], float]:
    started = perf_counter()
    config = _config(state)
    assert state.tick < 40
    gp = _private_gp(state.gp)
    positions = np.array(state.positions, dtype=float, copy=True)
    headings = np.array(state.headings, dtype=float, copy=True)
    steps = min(4, 40 - state.tick)
    base = mapping._select_targets(gp, positions, headings, state.query, config, steps)
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    directions = np.vstack((np.zeros((1, 2)), np.column_stack((np.cos(angles), np.sin(angles)))))
    options = np.clip(
        positions[:, None, :] + config.max_speed * config.dt * steps * directions[None, :, :],
        0.0,
        np.asarray(config.domain),
    )
    actions = [base.copy()]
    for robot in range(2):
        for option in options[robot]:
            candidate = base.copy()
            candidate[robot] = option
            if not any(np.array_equal(candidate, existing) for existing in actions):
                actions.append(candidate)
    assert len(actions) <= 17
    return (actions, gp.counts.copy(), perf_counter() - started)


def forecast(state: ForecastState, action: FloatArray | None = None) -> dict[str, Any]:
    """Return a conditional nominal score without changing any live input.

    The geometric proxy always reaches the original deadline under ordinary B2.
    Acceptance means a computable score, never a physical safety claim.
    """
    started = perf_counter()
    config = _config(state)
    gp = _private_gp(state.gp)
    positions = np.array(state.positions, dtype=float, copy=True)
    headings = np.array(state.headings, dtype=float, copy=True)
    tick = int(state.tick)
    sites: list[Any] = []
    actions: list[Any] = []
    sample_ticks: list[int] = []
    controller_paths: list[Any] = []
    counters = {"controller_ticks": 0, "safety_interventions": 0}
    initial_min = mapping.segment_min_separation(positions, positions)
    physical: dict[str, Any] = {
        "minimum_segment_separation": float(initial_min),
        "maximum_speed": 0.0,
        "bounds_satisfied": bool(np.all(positions >= 0) and np.all(positions <= config.domain)),
    }
    variance = None
    next_mean = None
    failure = None
    target = None if action is None else np.asarray(action, dtype=float).copy()
    if target is not None:
        assert target.shape == (2, 2) and np.all(np.isfinite(target))
    try:
        while tick < 40:
            steps = min(4, 40 - tick)
            if not actions and target is not None:
                goals = target.copy()
            else:
                goals = mapping._select_targets(gp, positions, headings, state.query, config, steps)
            actions.append(goals.tolist())
            delta = goals - positions
            moved = np.linalg.norm(delta, axis=1) > 1e-10
            headings = np.where(moved, np.arctan2(delta[:, 1], delta[:, 0]), headings)
            path = [positions + offset / steps * delta for offset in range(steps + 1)]
            controller_paths.append(np.asarray(path).tolist())
            for before, after in zip(path[:-1], path[1:], strict=True):
                physical["minimum_segment_separation"] = min(
                    physical["minimum_segment_separation"],
                    float(mapping.segment_min_separation(before, after)),
                )
                physical["maximum_speed"] = max(
                    physical["maximum_speed"],
                    float(np.max(np.linalg.norm(after - before, axis=1) / config.dt)),
                )
                physical["bounds_satisfied"] &= bool(
                    np.all(after >= -1e-10) and np.all(after <= np.asarray(config.domain) + 1e-10)
                )
            positions = np.asarray(path[-1]).copy()
            tick += steps
            sites.append(positions.tolist())
            sample_ticks.append(tick)
            gp.update(positions, np.zeros(2))
            if len(sites) == 1 or tick == 40:
                variance = gp.predict(state.query, variance="latent").variance
                if len(sites) == 1:
                    next_mean = float(np.mean(variance))
        if variance is None:
            variance = gp.predict(state.query, variance="latent").variance
    except (mapping.ControlFailure, FloatingPointError, ValueError) as error:
        failure = f"{type(error).__name__}: {error}"
    accepted = failure is None and variance is not None
    return {
        "status": "accepted" if accepted else "rejected",
        "mode": "geometry_tail",
        "terminal_scoring_horizon": "original_deadline",
        "terminal_time_s": tick * config.dt if variance is not None and accepted else None,
        "terminal_mean": float(np.mean(variance)) if variance is not None and accepted else None,
        "terminal_max": float(np.max(variance)) if variance is not None and accepted else None,
        "terminal_variance": variance.tolist() if variance is not None and accepted else None,
        "next_mean": next_mean,
        "sites": sites,
        "actions": actions,
        "sample_ticks": sample_ticks,
        "paths": controller_paths,
        "predicted_measurements": len(sites) * 2,
        "observations_before": state.gp.observation_count,
        "observations_after": gp.observation_count,
        "counts": gp.counts.copy(),
        "counter_scope": COUNTER_SCOPE,
        **counters,
        "physical": physical,
        "proxy_constraint_violations": [
            name
            for name, violated in (
                ("bounds", not physical["bounds_satisfied"]),
                (
                    "separation",
                    physical["minimum_segment_separation"] < config.min_separation - 1e-09,
                ),
                ("speed", physical["maximum_speed"] > config.max_speed + 1e-09),
            )
            if violated
        ],
        "physical_prediction_valid": bool(
            accepted
            and physical["bounds_satisfied"]
            and (physical["minimum_segment_separation"] >= config.min_separation - 1e-09)
            and (physical["maximum_speed"] <= config.max_speed + 1e-09)
        ),
        "forecast_scope": "nominal_motion_all_remaining_measurements_received_fixed_exact_gp",
        "geometry_acceptance_scope": "computable_proxy_score_not_physical_safety",
        "failure": failure,
        "elapsed_s": perf_counter() - started,
    }


def evaluate(
    state: ForecastState, *, base_forecast: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Score the fixed ordered action list, preserving B2 on 1e-12 ties.

    Optional base_forecast must correspond exactly to this state's first action
    in the geometric proxy. Its original cost is reported separately when reused.
    """
    started = perf_counter()
    actions, construction_counts, construction_s = _build_actions(state)
    assert 1 <= len(actions) <= 17
    if base_forecast is not None:
        assert base_forecast["mode"] == "geometry_tail"
        assert base_forecast["actions"] and np.array_equal(base_forecast["actions"][0], actions[0])
    candidates = []
    selected = None
    counts = dict.fromkeys(construction_counts, 0)
    controller_ticks = 0
    for index, action in enumerate(actions):
        reused = index == 0 and base_forecast is not None
        if index == 0 and base_forecast is not None:
            score = deepcopy(base_forecast)
        else:
            score = forecast(state, action)
        if not reused:
            for key in counts:
                counts[key] += score["counts"][key]
            controller_ticks += score["controller_ticks"]
        candidates.append(
            {
                "id": f"action-{index:02d}",
                "action": action.tolist(),
                "forecast": score,
                "reused": reused,
            }
        )
        if score["status"] == "accepted" and (
            selected is None
            or score["terminal_mean"] < candidates[selected]["forecast"]["terminal_mean"] - TIE_EPS
        ):
            selected = index
    return {
        "mode": "geometry_tail",
        "candidates": candidates,
        "selected_index": selected,
        "base_forecast": candidates[0]["forecast"],
        "base_reused": base_forecast is not None,
        "candidate_construction_s": construction_s,
        "candidate_construction_counts": construction_counts,
        "evaluation_counts": counts,
        "controller_ticks": controller_ticks,
        "reused_base_elapsed_s": base_forecast["elapsed_s"] if base_forecast is not None else 0.0,
        "counter_scope": COUNTER_SCOPE,
        "elapsed_s": perf_counter() - started,
    }
