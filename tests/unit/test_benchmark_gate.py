"""One-step public command gate for the pinned benchmark Euler model."""

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings, gate_benchmark_step


def test_native_step_translates_at_old_heading_then_clips_and_updates_yaw():
    settings = BenchmarkGateSettings(bounds=(0.0, 4.0, 0.0, 4.0), min_separation=0.1)
    result = gate_benchmark_step(
        np.array([[1.0, 2.0], [3.0, 2.0]]),
        np.array([0.0, math.pi / 2]),
        np.array([[0.26, 100.0], [0.1, -100.0]]),
        settings,
    )
    assert result.accepted and result.reason == "accepted"
    assert np.asarray(result.predicted_positions) == pytest.approx(
        np.array([[1.026, 2.0], [3.0, 2.01]])
    )
    assert result.predicted_headings == pytest.approx([0.13, math.pi / 2 - 0.05])
    assert np.asarray(result.applied_commands) == pytest.approx(
        np.array([[0.26, 1.3], [0.1, -0.5]])
    )


def test_explicit_joint_hold_does_not_translate_or_turn():
    result = gate_benchmark_step(
        [[1.0, 2.0], [3.0, 2.0]],
        [0.1, -0.4],
        [[0.26, 10.0], [0.2, -5.0]],
        BenchmarkGateSettings(bounds=(0.0, 4.0, 0.0, 4.0), min_separation=0.1),
        hold=True,
    )
    assert not result.accepted and result.reason == "explicit_hold"
    assert result.applied_commands == ((0.0, 0.0), (0.0, 0.0))
    assert result.predicted_positions == ((1.0, 2.0), (3.0, 2.0))
    assert result.predicted_headings == (0.1, -0.4)
    assert result.min_segment_separation == 2.0


def test_boundary_violation_holds_the_entire_team():
    result = gate_benchmark_step(
        [[0.99, 0.5], [0.2, 0.5]],
        [0.0, 0.0],
        [[0.26, 0.0], [0.1, 0.0]],
        BenchmarkGateSettings(bounds=(0.0, 1.0, 0.0, 1.0), min_separation=0.1),
    )
    assert not result.accepted and result.reason == "boundary_hold"
    assert result.applied_commands == ((0.0, 0.0), (0.0, 0.0))
    assert result.predicted_positions == ((0.99, 0.5), (0.2, 0.5))
    assert result.min_segment_separation == pytest.approx(0.79)


def test_interior_crossing_is_rejected_even_when_both_endpoints_are_separated():
    # Endpoints swap order and end .032 m apart, but the paths intersect mid-step.
    result = gate_benchmark_step(
        [[0.49, 0.5], [0.51, 0.5]],
        [0.0, math.pi],
        [[0.26, 0.0], [0.26, 0.0]],
        BenchmarkGateSettings(bounds=(0.0, 1.0, 0.0, 1.0), min_separation=0.01),
    )
    assert not result.accepted and result.reason == "separation_hold"
    assert result.applied_commands == ((0.0, 0.0), (0.0, 0.0))
    assert result.predicted_positions == ((0.49, 0.5), (0.51, 0.5))
    assert result.min_segment_separation == pytest.approx(0.02)


@pytest.mark.parametrize("hold", [False, True])
@pytest.mark.parametrize("positions", [[[1.01, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.55, 0.5]]])
def test_an_infeasible_initial_state_is_rejected_instead_of_claiming_safe_hold(positions, hold):
    with pytest.raises(ValueError, match="Initial state"):
        gate_benchmark_step(
            positions,
            [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]],
            BenchmarkGateSettings(bounds=(0.0, 1.0, 0.0, 1.0), min_separation=0.1),
            hold=hold,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"positions": [[float("nan"), 0.5]]},
        {"positions": []},
        {"positions": [0.5, 0.5]},
        {"headings": [float("inf")]},
        {"headings": []},
        {"headings": [1j]},
        {"requested_twists": [[0.1, float("nan")]]},
        {"requested_twists": [[0.1]]},
        {"requested_twists": [[-0.1, 0.0]]},
        {"requested_twists": [[0.27, 0.0]]},
        {"hold": "yes"},
    ],
)
def test_malformed_state_or_commands_raise_without_a_motion_result(changes):
    arguments = dict(
        positions=[[0.5, 0.5]],
        headings=[0.0],
        requested_twists=[[0.1, 0.0]],
        settings=BenchmarkGateSettings(bounds=(0.0, 1.0, 0.0, 1.0), min_separation=0.1),
    )
    with pytest.raises(ValueError):
        gate_benchmark_step(**{**arguments, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"bounds": (1.0, 0.0, 0.0, 1.0)},
        {"bounds": (0.0, 1.0, 0.0, float("inf"))},
        {"bounds": (0.0, 1.0)},
        {"min_separation": 0.0},
        {"min_separation": float("nan")},
        {"dt": -0.1},
        {"dt": True},
        {"r_min": 0.0},
        {"max_speed": float("inf")},
    ],
)
def test_invalid_gate_settings_are_rejected(changes):
    arguments = dict(bounds=(0.0, 1.0, 0.0, 1.0), min_separation=0.1)
    with pytest.raises(ValueError):
        BenchmarkGateSettings(**{**arguments, **changes})


def test_unrepresentable_pair_geometry_fails_instead_of_returning_infinite_clearance():
    with pytest.raises(ValueError, match="representable"):
        gate_benchmark_step(
            [[-1e308, 0.0], [1e308, 0.0]],
            [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]],
            BenchmarkGateSettings(bounds=(-1e308, 1e308, -1.0, 1.0), min_separation=0.1),
        )


@pytest.mark.parametrize("hold", [False, True])
def test_result_and_settings_do_not_alias_or_mutate_caller_arrays(hold):
    positions = np.array([[0.5, 0.5]])
    headings = np.array([0.0])
    commands = np.array([[0.26, 10.0]])
    bounds = [0.0, 1.0, 0.0, 1.0]
    settings = BenchmarkGateSettings(bounds=bounds, min_separation=0.1)
    result = gate_benchmark_step(positions, headings, commands, settings, hold=hold)
    assert np.array_equal(positions, [[0.5, 0.5]])
    assert np.array_equal(headings, [0.0])
    assert np.array_equal(commands, [[0.26, 10.0]])
    positions[:] = 100.0
    headings[:] = 100.0
    commands[:] = 100.0
    bounds[:] = [100.0] * 4
    assert result.predicted_positions[0][0] == pytest.approx(0.5 if hold else 0.526)
    assert settings.bounds == (0.0, 1.0, 0.0, 1.0)
    assert result.min_segment_separation is None
    with pytest.raises(FrozenInstanceError):
        result.reason = "modified"


def test_safe_interior_near_pass_is_accepted_with_its_minimum_distance():
    result = gate_benchmark_step(
        [[0.49, 0.5], [0.5, 0.485]],
        [0.0, math.pi / 2],
        [[0.26, 0.0], [0.26, 0.0]],
        BenchmarkGateSettings(bounds=(0.0, 1.0, 0.0, 1.0), min_separation=0.003),
    )
    assert result.accepted
    assert result.min_segment_separation == pytest.approx(math.sqrt(2) * 0.0025, abs=1e-12)


def test_stationary_native_vehicle_cannot_turn_in_place():
    result = gate_benchmark_step(
        [[0.5, 0.5]],
        [0.6],
        [[0.0, 100.0]],
        BenchmarkGateSettings(bounds=(0.0, 1.0, 0.0, 1.0), min_separation=0.1),
    )
    assert result.accepted
    assert result.applied_commands == ((0.0, 0.0),)
    assert result.predicted_positions == ((0.5, 0.5),)
    assert result.predicted_headings == (0.6,)
