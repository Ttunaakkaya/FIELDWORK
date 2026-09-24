"""The bounded one-robot extension keeps controller, sensing and artifact contracts."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from attain_sampling.sim import mapping, usv
from attain_sampling.sim.mapping import (
    ControlFailure,
    MappingConfig,
    initial_positions,
    run_mapping,
    segment_min_separation,
    usv_turn_radius,
)


def _config(**overrides: object) -> MappingConfig:
    return replace(
        MappingConfig(
            robot_count=1,
            model="usv_curvature",
            duration_s=10.0,
            grid_shape=(6, 4),
            dp_grid_shape=(4, 3),
            dp_horizon_steps=2,
        ),
        **overrides,
    )


@pytest.mark.parametrize("method", ["sweep", "greedy", "adaptive", "dp", "p"])
def test_single_usv_completes_and_serializes_absent_pairwise_metrics(method: str) -> None:
    config = _config()
    result = run_mapping(config, method)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "completed"
    assert result["summary"]["completion_time_s"] == config.duration_s
    assert result["summary"]["samples_attempted"] == 3
    assert result["summary"]["samples_assimilated"] == 3
    assert result["summary"]["min_separation"] is None
    assert all(frame["min_separation"] is None for frame in result["frames"])
    assert all(state["segment_min_separation"] is None for state in result["motion"])
    assert [sample["time_s"] for sample in result["samples"]] == [0.0, 5.0, 10.0]
    assert {sample["robot_id"] for sample in result["samples"]} == {0}
    radius = usv_turn_radius(config)
    for state in result["motion"]:
        positions = np.asarray(state["positions"])
        assert positions.shape == (1, 2)
        assert np.all(positions >= 0) and np.all(positions <= config.domain)
        assert (
            usv.loiter_assignment(
                positions,
                np.asarray(state["headings"]),
                radius=radius,
                domain=config.domain,
                min_separation=config.min_separation,
            )
            is not None
        )
    executed = [event for event in result["controls"] if event["phase"] == "execution"]
    assert len(executed) == round(config.duration_s / config.dt)
    assert all(event["certified_arc_separation"] is None for event in executed)
    assert all(event["segment_min_separation"] is None for event in executed)
    assert result["summary"]["max_turn_rate_observed"] <= config.max_turn_rate + 1e-9


@pytest.mark.parametrize("method", ["sweep", "greedy", "adaptive"])
def test_single_usv_nominal_preview_matches_execution(method: str) -> None:
    result = run_mapping(_config(), method)
    for state in result["motion"]:
        np.testing.assert_allclose(state["positions"], state["planned_positions"], atol=1e-12)
    for frame in result["frames"]:
        assert frame["mean_variance"] == pytest.approx(frame["planned_mean_variance"], abs=1e-8)


@pytest.mark.parametrize("model", ["holonomic", "usv", "usv_curvature"])
def test_single_robot_disturbed_loss_case_keeps_original_sample_clock(model: str) -> None:
    config = _config(model=model, duration_s=7.0, dropout_prob=1.0, drift_strength=0.35)
    result = run_mapping(config, "adaptive")
    json.dumps(result, allow_nan=False)
    assert result["status"] == "completed"
    assert result["summary"]["samples_attempted"] == 2
    assert result["summary"]["samples_received"] == 0
    assert result["summary"]["mean_variance"] == pytest.approx(config.signal_variance)
    assert result["frames"][-1]["time_s"] == 7.0
    assert [sample["time_s"] for sample in result["samples"]] == [0.0, 5.0]


def test_single_robot_qp_has_no_pairwise_constraints() -> None:
    result = run_mapping(_config(model="holonomic", controller="qp", duration_s=5.0), "adaptive")
    json.dumps(result, allow_nan=False)
    assert result["status"] == "completed"
    assert result["summary"]["min_separation"] is None
    assert result["summary"]["qp_failures"] == 0


def test_single_robot_partial_failure_serializes_absent_pairwise_metrics(monkeypatch) -> None:
    original = mapping._advance

    def reject_execution(positions, headings, targets, config, tick, **kwargs):
        if kwargs.get("disturbed"):
            event = {
                "phase": "execution",
                "backend": "arc_filter",
                "status": "test_rejection",
                "failure_reason": "injected rejected command",
                "tick": tick,
                "time_s": tick * config.dt,
                "wall_s": 0.0,
                "success": False,
            }
            kwargs["control_events"].append(event)
            raise ControlFailure(event)
        return original(positions, headings, targets, config, tick, **kwargs)

    monkeypatch.setattr(mapping, "_advance", reject_execution)
    result = run_mapping(_config(), "adaptive")
    json.dumps(result, allow_nan=False)
    assert result["status"] == "failed"
    assert result["summary"]["completion_time_s"] == 0.0
    assert result["summary"]["min_separation"] is None
    assert result["frames"][-1]["min_separation"] is None
    assert result["summary"]["samples_attempted"] == 1


def test_empty_pairwise_minimum_is_only_an_internal_neutral_element() -> None:
    positions = initial_positions(_config())
    assert segment_min_separation(positions, positions) == math.inf
    # There is no inter-robot clearance requirement in a one-robot holonomic field.
    config = _config(model="holonomic", domain=(10.0, 1.0), min_separation=2.0)
    np.testing.assert_array_equal(initial_positions(config), [[1.0, 0.35]])
    with pytest.raises(ValueError, match="too narrow"):
        replace(config, robot_count=2)


@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("model", ["holonomic", "usv", "usv_curvature"])
def test_historical_initial_geometry_is_unchanged(count: int, model: str) -> None:
    config = _config(robot_count=count, model=model)
    ys = (np.arange(count) + 0.35) * 40.0 / count
    xs = (
        2.0 / 0.45 + 1.0 + (np.arange(count) % 2) * (4.0 / 0.45 + 2.0)
        if model == "usv_curvature"
        else np.full(count, 3.0)
    )
    np.testing.assert_array_equal(initial_positions(config), np.column_stack((xs, ys)))


@pytest.mark.parametrize("count", [0, 5, -1, True, 1.0])
def test_robot_count_extension_is_bounded(count) -> None:
    with pytest.raises(ValueError, match="robot_count"):
        _config(robot_count=count)
