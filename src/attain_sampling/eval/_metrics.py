"""Metrics and independently rebuilt forecasts from recorded mission execution.

These calculations consume run artifacts only. They retain the historical
route-plus-hold forecast and score warnings against each method's own outcome.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from attain_sampling.attainability.budget import mission_budget
from attain_sampling.gp.exact import ExactGP

FORECAST_METHODS = ("adaptive", "dp", "p")


FORECAST_TOLERANCE = 1e-8


def _epoch_frames(run: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    config = run["config"]
    period = config["sample_period_s"]
    return [
        frame
        for frame in run["frames"]
        if math.isclose(frame["time_s"] / period, round(frame["time_s"] / period), abs_tol=1e-9)
    ]


def one_step_forecast_errors(run: Mapping[str, Any]) -> list[float]:
    """Realised minus forecast mean latent variance, one sampling epoch ahead.

    Only B2, B3 and P forecast one epoch ahead from the belief they act on. B0/B1
    record an open-loop nominal forecast from the mission start instead, which is a
    different quantity, so they return no values here.
    """
    if run["method"] not in FORECAST_METHODS:
        return []
    frames = _epoch_frames(run)
    return [
        float(frame["mean_variance"]) - float(frame["planned_mean_variance"])
        for frame in frames[1:]
        if frame.get("planned_mean_variance") is not None
    ]


def run_metrics(run: Mapping[str, Any], target: float) -> dict[str, Any]:
    """Mission metrics recomputed from one recorded run."""
    summary = run["summary"]
    completed = run.get("status", "completed") == "completed"
    frames = _epoch_frames(run)
    reach = next(
        (float(frame["time_s"]) for frame in frames if frame["mean_variance"] <= target), None
    )
    errors = one_step_forecast_errors(run)
    plan_times = [float(plan["planning_wall_s"]) for plan in run.get("plans", [])]
    events = run.get("plan_events", [])
    return {
        "status": run.get("status", "completed"),
        "failure_time_s": None if completed else run["failure"]["last_executed_time_s"],
        "rmse": float(summary["rmse"]),
        "mean_variance": float(summary["mean_variance"]),
        "max_variance": float(summary["max_variance"]),
        "target_reached": bool(completed and summary["mean_variance"] <= target),
        "first_reach_time_s": reach,
        "path_length": float(summary["path_length"]),
        "samples_received": int(summary["samples_received"]),
        "samples_attempted": int(summary["samples_attempted"]),
        "runtime_s": float(summary["runtime_s"]),
        "planning_s": float(summary["planning_s"]),
        "plan_wall_median_s": float(np.median(plan_times)) if plan_times else None,
        "plan_wall_p95_s": float(np.quantile(plan_times, 0.95)) if plan_times else None,
        "gp_s": float(summary["gp_s"]),
        "control_s": float(summary["control_s"]),
        "control_rollout_s": float(summary["control_rollout_s"]),
        "min_separation": float(summary["min_separation"]),
        "max_speed_observed": float(summary["max_speed_observed"]),
        "control_interventions": int(summary["control_interventions"]),
        "qp_failures": int(summary["qp_failures"]),
        "planning_failures": int(summary["planning_failures"]),
        "gp_failures": int(summary["gp_failures"]),
        "plans_generated": int(summary["plans_generated"]),
        "decisions_replaced": sum(event["action"] == "replaced" for event in events),
        "decisions_retained": sum(event["action"] == "retained" for event in events),
        "event_triggered_decisions": sum(
            event["trigger"] in {"execution_deviation", "control_intervention"} for event in events
        ),
        "one_step_forecast_error_mean": float(np.mean(errors)) if errors else None,
        "one_step_forecast_error_abs_mean": float(np.mean(np.abs(errors))) if errors else None,
    }


def _belief(run: Mapping[str, Any], moment: float) -> ExactGP:
    config = run["config"]
    gp = ExactGP(
        length_scale=config["length_scale"],
        signal_variance=config["signal_variance"],
        noise_variance=config["noise_std"] ** 2,
    )
    received = [
        sample
        for sample in run["samples"]
        if sample["received"] and sample["time_s"] <= moment + 1e-9
    ]
    if received:
        gp.update(
            np.asarray([sample["actual_position"] for sample in received], dtype=float),
            np.asarray([sample["value"] for sample in received], dtype=float),
        )
    return gp


def hold_continued_forecast(
    run: Mapping[str, Any], plan: Mapping[str, Any], sites_key: str = "targets_by_epoch"
) -> tuple[float, int]:
    """Mission-end mean latent variance of a recorded plan held at its last sites.

    The same continuation P scores its candidates with, applied by the evaluator to a
    plan that never computed it. Exact GP only: the belief is rebuilt from the samples
    the run had received when the plan was made. Returns the forecast and the number of
    remaining sampling epochs it covers.
    """
    config = run["config"]
    if config["gp_backend"] != "exact":
        raise ValueError("hold-continued forecasts are recomputed for exact-GP runs only")
    moment = float(plan["generated_at_s"])
    gp = _belief(run, moment)
    if gp.observation_count != plan["belief_observation_count"]:
        raise RuntimeError("rebuilt belief does not match the plan's recorded belief")
    budget = mission_budget(
        now_s=moment,
        mission_end_s=config["duration_s"],
        sample_period_s=config["sample_period_s"],
        robot_count=config["robot_count"],
        max_speed=config["max_speed"],
    )
    sites = np.asarray(plan[sites_key], dtype=float).reshape(-1, config["robot_count"], 2)
    remaining = budget.remaining_sample_epochs
    if len(sites) > remaining:
        raise RuntimeError("plan covers more epochs than the mission has left")
    last = sites[-1] if len(sites) else np.asarray(plan["starts"], dtype=float)
    held = np.repeat(last[None], remaining - len(sites), axis=0)
    future = np.concatenate((sites, held)).reshape(-1, 2) if remaining else np.empty((0, 2))
    xx, yy = np.meshgrid(run["field"]["x"], run["field"]["y"])
    query = np.column_stack((xx.ravel(), yy.ravel()))
    variance = (
        gp.fantasy_variance(query, future)
        if len(future)
        else gp.predict(query, variance="latent").variance
    )
    return float(np.mean(np.maximum(variance, 0.0))), remaining


def _epoch_plans(run: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The one decision each method makes at every sampling epoch before the deadline."""
    config = run["config"]
    period = config["sample_period_s"]
    by_epoch: dict[int, Mapping[str, Any]] = {}
    for plan in run.get("plans", []):
        ratio = float(plan["generated_at_s"]) / period
        if not math.isclose(ratio, round(ratio), abs_tol=1e-9):
            continue
        epoch = round(ratio)
        trigger = plan.get("decision", {}).get("trigger")
        if trigger in {"execution_deviation", "control_intervention"}:
            continue
        if epoch in by_epoch:
            raise RuntimeError(f"two epoch decisions at epoch {epoch}")
        by_epoch[epoch] = plan
    return [by_epoch[key] for key in sorted(by_epoch)]


def warning_series(run: Mapping[str, Any], target: float) -> list[dict[str, Any]]:
    """Per-epoch mission-end forecasts and warnings for a B3 or P run (exact GP)."""
    method = run["method"]
    if method not in {"dp", "p"}:
        raise ValueError("warnings are defined for the planning methods dp and p")
    rows = []
    for plan in _epoch_plans(run):
        if method == "p":
            risk = plan["target_risk"]
            best = float(risk["best_candidate_mission_end_mean_variance"])
            selected = float(risk["selected_mission_end_mean_variance"])
            # P scores the sites its rollout predicts; recomputing its selected value from
            # the record is an independent check that the evaluator's continuation is P's.
            recomputed, remaining = hold_continued_forecast(run, plan, "predicted_sample_sites")
            if abs(recomputed - selected) > FORECAST_TOLERANCE:
                raise RuntimeError(f"P forecast not reproduced: {recomputed} vs {selected}")
            if remaining != plan["budget"]["remaining_sample_epochs"]:
                raise RuntimeError("P budget does not match the global clock")
        else:
            best, remaining = hold_continued_forecast(run, plan)
            selected = best
        rows.append(
            {
                "time_s": float(plan["generated_at_s"]),
                "remaining_sample_epochs": remaining,
                "forecast_best": best,
                "forecast_selected": selected,
                "warning": best > target,
                "warning_selected": selected > target,
            }
        )
    return rows
