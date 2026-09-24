"""Paired task statistics with explicit failed-run exclusion and warning accounting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

PAIR_METRICS = ("rmse", "mean_variance", "max_variance", "path_length", "planning_s", "runtime_s")


DESCRIBE_METRICS = (
    "rmse",
    "mean_variance",
    "max_variance",
    "path_length",
    "samples_received",
    "runtime_s",
    "planning_s",
    "one_step_forecast_error_mean",
    "one_step_forecast_error_abs_mean",
    "plans_generated",
    "decisions_replaced",
    "decisions_retained",
    "event_triggered_decisions",
)


def completed(run: Mapping[str, Any] | None) -> bool:
    return run is not None and run["status"] == "completed"


def stats_settings(protocol: Mapping[str, Any]) -> dict[str, Any]:
    settings = protocol["analysis"]["bootstrap"]
    return {
        "resamples": settings["resamples"],
        "seed": settings["seed"],
        "level": settings["level"],
        "tie_tolerance": protocol["analysis"]["tie_tolerance"],
    }


def paired_statistics(
    differences: Sequence[float],
    *,
    resamples: int,
    seed: int,
    level: float,
    tie_tolerance: float,
) -> dict[str, Any]:
    """Mean and median paired difference with a task-level percentile bootstrap."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("differences must be a finite one-dimensional sequence")
    if not 0 < level < 1 or resamples < 1:
        raise ValueError("level must lie in (0, 1) and resamples must be positive")
    count = len(values)
    result: dict[str, Any] = {
        "n": count,
        "negative": int(np.sum(values < -tie_tolerance)),
        "ties": int(np.sum(np.abs(values) <= tie_tolerance)),
        "positive": int(np.sum(values > tie_tolerance)),
    }
    if not count:
        return {**result, "mean": None, "median": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, count, size=(resamples, count))].mean(axis=1)
    tail = (1 - level) / 2
    return {
        **result,
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "ci_low": float(np.quantile(means, tail)),
        "ci_high": float(np.quantile(means, 1 - tail)),
    }


def describe_method(rows: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    """Per-method distribution over tasks; failed runs are counted, not averaged."""
    runs = [row["runs"][method] for row in rows]
    done = [run for run in runs if completed(run)]
    summary: dict[str, Any] = {
        "tasks": len(runs),
        "failed": len(runs) - len(done),
        "target_reached": sum(run["target_reached"] for run in done),
        "min_separation": min((run["min_separation"] for run in runs), default=None),
        "qp_failures": sum(run["qp_failures"] for run in runs),
        "planning_failures": sum(run["planning_failures"] for run in runs),
    }
    reach = [run["first_reach_time_s"] for run in done if run["target_reached"]]
    summary["first_reach_time_median_s"] = float(np.median(reach)) if reach else None
    for metric in DESCRIBE_METRICS:
        values = [run[metric] for run in done if run.get(metric) is not None]
        summary[metric] = (
            {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
            if values
            else None
        )
    return summary


def paired_metric(
    left: Sequence[Mapping[str, Any]],
    right: Sequence[Mapping[str, Any]],
    metric: str,
    stats: Mapping[str, Any],
) -> dict[str, Any]:
    """Left minus right on tasks where both runs completed; exclusions are reported."""
    if len(left) != len(right):
        raise ValueError("paired sequences must cover the same tasks")
    keep = [(a, b) for a, b in zip(left, right, strict=True) if completed(a) and completed(b)]
    differences = [float(a[metric]) - float(b[metric]) for a, b in keep]
    return {
        **paired_statistics(differences, **stats),
        "excluded_failed_pairs": len(left) - len(keep),
    }


def target_table(
    left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    """Paired fixed-target outcomes; a failed run counts as not reaching the target."""
    table = {"both": 0, "left_only": 0, "right_only": 0, "neither": 0}
    for a, b in zip(left, right, strict=True):
        if a["target_reached"] and b["target_reached"]:
            table["both"] += 1
        elif a["target_reached"]:
            table["left_only"] += 1
        elif b["target_reached"]:
            table["right_only"] += 1
        else:
            table["neither"] += 1
    return table


def warning_summary(runs: Sequence[Mapping[str, Any]], key: str = "warning") -> dict[str, Any]:
    """How well a method's per-epoch warning calls that method's own mission outcome."""
    done = [run for run in runs if completed(run) and run.get("warnings")]
    if not done:
        return {"tasks": 0}
    epochs = len(done[0]["warnings"])
    if any(len(run["warnings"]) != epochs for run in done):
        raise ValueError("every task must have the same number of epoch decisions")
    per_epoch = []
    for epoch in range(epochs):
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for run in done:
            warned = bool(run["warnings"][epoch][key])
            missed = not run["target_reached"]
            if warned:
                counts["tp" if missed else "fp"] += 1
            else:
                counts["fn" if missed else "tn"] += 1
        missed_total = counts["tp"] + counts["fn"]
        reached_total = counts["fp"] + counts["tn"]
        row = done[0]["warnings"][epoch]
        per_epoch.append(
            {
                "epoch": epoch,
                "time_s": row["time_s"],
                "remaining_sample_epochs": row["remaining_sample_epochs"],
                **counts,
                "recall": counts["tp"] / missed_total if missed_total else None,
                "false_alarm_rate": counts["fp"] / reached_total if reached_total else None,
            }
        )
    stable: dict[str, list[int | None]] = {"missed": [], "reached": []}
    first_warning: list[int | None] = []
    for run in done:
        flags = [bool(item[key]) for item in run["warnings"]]
        missed = not run["target_reached"]
        first_warning.append(next((i for i, flag in enumerate(flags) if flag), None))
        # Earliest epoch from which every later warning agrees with the outcome.
        start: int | None = None
        for index in range(epochs - 1, -1, -1):
            if flags[index] != missed:
                break
            start = index
        stable["missed" if missed else "reached"].append(start)
    return {
        "tasks": len(done),
        "missed": len(stable["missed"]),
        "reached": len(stable["reached"]),
        "epochs": epochs,
        "per_epoch": per_epoch,
        "first_warning_epoch": first_warning,
        "stable_correct_epoch": stable,
        "never_stable": {
            outcome: sum(value is None for value in values) for outcome, values in stable.items()
        },
    }


def runs_for(rows: Sequence[Mapping[str, Any]], method: str) -> list[Any]:
    return [row["runs"][method] for row in rows]


def pair_metrics(
    left: Sequence[Mapping[str, Any]],
    right: Sequence[Mapping[str, Any]],
    metrics: Sequence[str],
    stats: Mapping[str, Any],
) -> dict[str, Any]:
    return {metric: paired_metric(left, right, metric, stats) for metric in metrics}
