from math import atan, cos, pi, sin

import numpy as np
import pytest

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.control.benchmark_routes import native_route_step

SETTINGS = BenchmarkGateSettings(bounds=(-2.0, 4.0, -2.0, 4.0), min_separation=0.5)


def test_los_cross_track_feedback_uses_native_old_heading_translation() -> None:
    # For an eastward line, cross-track error is y and LOS subtracts atan(y/delta).
    # The reference travels over a ROS Float32 before proportional feedback.
    result = native_route_step([[0.5, 0.01]], [0.0], [[[0.0, 0.0], [2.0, 0.0]]], SETTINGS)
    omega = 10.0 * float(np.float32(-atan(0.01 / 0.2)))
    assert result.accepted
    assert np.allclose(result.applied_commands, [[0.26, omega]], rtol=0, atol=1e-14)
    assert np.allclose(result.predicted_positions, [[0.526, 0.01]], rtol=0, atol=1e-14)
    assert result.predicted_headings == pytest.approx((0.1 * omega,))


def test_heading_feedback_wraps_quaternion_yaw_before_native_turn_limit() -> None:
    reference = -pi + 0.02
    unwrapped_heading = pi - 0.02 + 4 * pi
    endpoint = [cos(reference), sin(reference)]
    result = native_route_step(
        [[0.0, 0.0]], [unwrapped_heading], [[[0.0, 0.0], endpoint]], SETTINGS
    )
    expected_omega = 10.0 * (float(np.float32(reference)) - (pi - 0.02) + 2 * pi)
    assert result.applied_commands[0][1] == pytest.approx(expected_omega)
    assert result.predicted_headings[0] == pytest.approx(unwrapped_heading + 0.1 * expected_omega)

    turn = native_route_step([[0.0, 0.0]], [0.0], [[[0.0, 0.0], [0.0, 1.0]]], SETTINGS)
    assert turn.applied_commands == ((0.26, 1.3),)
    assert turn.predicted_positions == ((0.026000000000000002, 0.0),)
    assert turn.predicted_headings == (0.13,)


def test_straight_native_fixture_continues_past_target_line_endpoint() -> None:
    # LOS tracks an infinite directed line: the adapter does not invent a stop
    # or waypoint switch when a robot passes the endpoint.
    positions = [[0.0, 0.0], [0.0, 3.0]]
    headings = [0.0, 0.0]
    lines = [[[0.0, 0.0], [0.1, 0.0]], [[0.0, 3.0], [0.1, 3.0]]]
    for _ in range(20):
        result = native_route_step(positions, headings, lines, SETTINGS)
        assert result.accepted
        positions = result.predicted_positions
        headings = result.predicted_headings
    assert np.allclose(positions, [[0.52, 0.0], [0.52, 3.0]], rtol=0, atol=1e-14)
    assert headings == (0.0, 0.0)


def test_route_requests_obey_explicit_hold_and_joint_boundary_gate() -> None:
    positions = [[3.99, 0.0], [0.0, 3.0]]
    lines = [[[0.0, 0.0], [4.0, 0.0]], [[0.0, 3.0], [4.0, 3.0]]]
    for hold, reason in ((True, "explicit_hold"), (False, "boundary_hold")):
        result = native_route_step(positions, [0.0, 0.0], lines, SETTINGS, hold=hold)
        assert not result.accepted
        assert result.reason == reason
        assert result.applied_commands == ((0.0, 0.0), (0.0, 0.0))
        assert result.predicted_positions == ((3.99, 0.0), (0.0, 3.0))


def test_target_lines_require_exactly_two_distinct_finite_points_per_robot() -> None:
    invalid_lines = (
        [[[0.0, 0.0], [0.0, 0.0]]],
        [[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]],
        [[[0.0, 0.0], [float("nan"), 0.0]]],
        [],
    )
    for lines in invalid_lines:
        with pytest.raises(ValueError, match="paths"):
            native_route_step([[0.0, 0.0]], [0.0], lines, SETTINGS)
