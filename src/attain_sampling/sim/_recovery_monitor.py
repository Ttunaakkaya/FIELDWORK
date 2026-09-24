"""Private received-history warning model; no mission truth or future innovations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np

from attain_sampling.gp.exact import ExactGP
from attain_sampling.gp.protocol import FloatArray
from attain_sampling.sim import mapping
from attain_sampling.sim._recovery_forecast import ForecastState, forecast


def snapshot(owner: mapping._MissionExecution) -> ForecastState:
    assert isinstance(owner.actual_gp, ExactGP)
    return ForecastState(
        gp=owner.actual_gp,
        positions=owner.positions.copy(),
        headings=owner.headings.copy(),
        tick=owner.tick,
        query=owner.grid.copy(),
        config=replace(owner.config, seed=0, drift_strength=0.0, dropout_prob=0.0),
    )


def value_of(row: Any) -> Any:
    return row.get("terminal_mean") if row.get("status") == "accepted" else None


def observation(owner: mapping._MissionExecution, variance: FloatArray) -> dict[str, Any]:
    return {
        "state": deepcopy(snapshot(owner)),
        "mean": float(np.mean(variance)),
        "motion": deepcopy(owner.motion[-4:]) if owner.tick else [],
    }


def progress_reference(previous: Any, current: Any) -> Any:
    """Re-execute issued command times nominally, from the previous actual pose."""
    state = previous["state"]
    positions, headings = (state.positions.copy(), state.headings.copy())
    sites = []
    for record in current["motion"]:
        tick = round(record["time_s"] / state.config.dt)
        pieces = record.get("pieces")
        if pieces:
            first, second = pieces
            full, middle_heading, *_ = mapping._advance(
                positions,
                headings,
                np.asarray(first["targets"]),
                state.config,
                tick,
                disturbed=False,
            )
            fraction = (first["end_time_s"] - first["start_time_s"]) / state.config.dt
            positions = positions + fraction * (full - positions)
            positions, headings, *_ = mapping._advance(
                positions,
                middle_heading,
                np.asarray(second["targets"]),
                state.config,
                tick,
                disturbed=False,
                duration_s=second["end_time_s"] - second["start_time_s"],
            )
        else:
            positions, headings, *_ = mapping._advance(
                positions,
                headings,
                np.asarray(record["targets"]),
                state.config,
                tick,
                disturbed=False,
            )
        sites.append(positions.tolist())
    predicted = float(np.mean(state.gp.fantasy_variance(state.query, positions)))
    return {
        "start_tick": state.tick,
        "end_tick": current["state"].tick,
        "nominal_gain": previous["mean"] - predicted,
        "actual_gain": previous["mean"] - current["mean"],
        "nominal_next_mean": predicted,
        "nominal_tick_positions": sites,
    }


def monitor(observations: Any, base_action: Any = None) -> Any:
    current = observations[-1]
    result = forecast(current["state"], action=base_action)
    nominal = value_of(result)
    references = [
        progress_reference(observations[i - 1], observations[i])
        for i in range(max(1, len(observations) - 2), len(observations))
    ]
    denominator = sum(r["nominal_gain"] for r in references)
    ratio = (
        float(np.clip(sum(r["actual_gain"] for r in references) / denominator, 0, 1))
        if len(references) == 2 and denominator > 1e-12
        else 1.0
    )
    scenario = (
        current["mean"] - ratio * (current["mean"] - nominal) if nominal is not None else None
    )
    target = current["state"].config.target_mean_variance
    return {
        "nominal_terminal": nominal,
        "progress_terminal": scenario,
        "nominal_margin": target - nominal if nominal is not None else None,
        "progress_margin": target - scenario if scenario is not None else None,
        "nominal_warning": bool(nominal is not None and nominal > target),
        "progress_warning": bool(scenario is not None and scenario > target),
        "ratio": ratio,
        "ratio_status": "two_intervals"
        if len(references) == 2 and denominator > 1e-12
        else "insufficient_or_degenerate",
        "references": references,
        "forecast": result,
    }
