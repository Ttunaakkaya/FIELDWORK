"""Experimental one-interval action scoring after an observed measurement loss.

Both objectives use the same bounded native actions, nominal controller previews,
and four exact receipt subsets. Their only difference is which score selects the
action. Scores concern the next sensing epoch, never the deadline target or a
calibrated failure probability. Actual delayed execution remains the mission's job.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from attain_sampling.planning.receipt_forecast import forecast_next_receipts
from attain_sampling.sim import mapping
from attain_sampling.sim._recovery_forecast import TIE_EPS, ForecastState, _build_actions


def evaluate_loss(
    state: ForecastState,
    *,
    received: int,
    attempted: int,
    receipt_weighted: bool,
    control_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select from at most 17 actions, keeping the first action on numerical ties.

    The caller supplies only completed receipt history. No outcome, future loss,
    or simulator disturbance is consulted, and no observations enter the live GP.
    Rejected previews remain in the table and their control events remain visible.
    If every candidate fails, the caller retains ordinary B2 behavior explicitly.
    """
    if type(received) is not int or type(attempted) is not int or not 0 <= received <= attempted:
        raise ValueError("receipt counts must be integers with 0 <= received <= attempted")
    nominal = replace(
        state,
        config=replace(state.config, seed=0, dropout_prob=0.0, drift_strength=0.0),
    )
    actions, _, _ = _build_actions(nominal)
    a, b = received + 1, attempted - received + 1
    denominator = (a + b) * (a + b + 1)
    subset_weights = [
        b * (b + 1) / denominator,
        a * b / denominator,
        a * b / denominator,
        a * (a + 1) / denominator,
    ]
    candidates: list[dict[str, Any]] = []
    selected: int | None = None
    selected_score: float | None = None
    for index, action in enumerate(actions):
        candidate: dict[str, Any] = {
            "id": f"action-{index:02d}",
            "action": action.tolist(),
            "status": "rejected",
            "failure": None,
            "preview": None,
            "subset_mean_variances": None,
            "expected_mean_variance": None,
        }
        try:
            path, _, _ = mapping._preview(
                nominal.positions.copy(),
                nominal.headings.copy(),
                action.copy(),
                nominal.config,
                nominal.tick,
                4,
                control_events=control_events,
            )
            forecast = forecast_next_receipts(
                nominal.gp,
                nominal.query,
                path[-1],
                received=received,
                attempted=attempted,
            )
            candidate.update(
                status="accepted",
                preview=np.asarray(path).tolist(),
                subset_mean_variances=list(forecast.subset_mean_variances),
                expected_mean_variance=forecast.expected_mean_variance,
            )
            score = (
                forecast.expected_mean_variance
                if receipt_weighted
                else forecast.subset_mean_variances[3]
            )
            if selected_score is None or score < selected_score - TIE_EPS:
                selected, selected_score = index, score
        except (mapping.ControlFailure, FloatingPointError, ValueError) as error:
            candidate["failure"] = f"{type(error).__name__}: {error}"
        candidates.append(candidate)
    return {
        "mode": "receipt_one_interval",
        "objective": "receipt_weighted" if receipt_weighted else "all_received",
        "past_received": received,
        "past_attempted": attempted,
        "subset_weights": subset_weights,
        "selected_index": selected,
        "candidates": candidates,
        "fallback": "ordinary_B2" if selected is None else None,
    }
