"""Ordinary adaptation selects jointly reachable samples without a target threshold."""

from itertools import product

import numpy as np
import pytest

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.gp.exact import ExactGP
from attain_sampling.planning.benchmark_adaptive import plan_benchmark_adaptive


def _native_sites(lines, positions, headings, ticks):
    """Independent scalar Euler/LOS calculation for this unconstrained fixture."""
    points = np.array(positions, dtype=float)
    yaw = np.array(headings, dtype=float)
    for _ in range(ticks):
        for robot, (start, end) in enumerate(lines):
            angle = np.arctan2(end[1] - start[1], end[0] - start[0])
            offset = points[robot] - start
            cross = -np.sin(angle) * offset[0] + np.cos(angle) * offset[1]
            reference = float(np.float32(angle - np.arctan(cross / 0.2)))
            error = reference - np.arctan2(np.sin(yaw[robot]), np.cos(yaw[robot]))
            if error > np.pi:
                error -= 2 * np.pi
            elif error < -np.pi:
                error += 2 * np.pi
            points[robot] += 0.026 * np.array([np.cos(yaw[robot]), np.sin(yaw[robot])])
            yaw[robot] += 0.1 * np.clip(10 * error, -1.3, 1.3)
    assert np.min(points[:, 1]) > -2 and np.max(points[:, 1]) < 5
    assert np.linalg.norm(points[0] - points[1]) > 0.1
    return points


def _dense_variance(query, observations):
    def kernel(first, second):
        distance = (first[:, None] - second[None, :]) / 0.3
        return np.exp(-0.5 * np.sum(distance**2, axis=-1))

    covariance = kernel(observations, observations) + (0.01 + 1e-10) * np.eye(len(observations))
    cross = kernel(query, observations)
    return 1 - np.sum(cross * np.linalg.solve(covariance, cross.T).T, axis=1)


def test_joint_choice_matches_independent_dense_oracle_and_preserves_gp():
    positions = np.array([[0.0, 0.0], [0.0, 3.0]])
    active = (((0.0, 0.0), (2.0, 0.0)), ((0.0, 3.0), (2.0, 3.0)))
    observations = np.array([[0.2, 0.0], [0.5, 0.0], [0.2, 3.0], [0.5, 3.0]])
    query = np.array([[0.0, -0.4], [-0.4, -0.4], [0.0, 2.6], [-0.4, 2.6]])
    gp = ExactGP(length_scale=0.3, noise_variance=0.01)
    gp.update(observations, np.array([1.0, 2.0, 3.0, 4.0]))
    before = gp.predict(query, variance="latent")
    settings = BenchmarkGateSettings((-3.0, 3.0, -2.0, 5.0), 0.1)
    length = np.hypot(6.0, 7.0)
    candidates = [
        [line, ((0.0, y), (length, y)), ((0.0, y), (-length, y))]
        for line, y in zip(active, (0.0, 3.0), strict=True)
    ]
    expected = []
    for lines in product(*candidates):
        samples = _native_sites(lines, positions, [0.0, 0.0], 37)
        expected.append(
            (float(_dense_variance(query, np.vstack((observations, samples))).mean()), lines)
        )
    score, lines = min(expected, key=lambda item: item[0])
    decision = plan_benchmark_adaptive(
        gp,
        query,
        positions,
        [0.0, 0.0],
        active,
        current_tick=3,
        deadline_tick=100,
        sensing_ticks=40,
        settings=settings,
        fan_size=2,
    )
    assert np.asarray(decision.chosen_paths) == pytest.approx(np.asarray(lines))
    assert decision.chosen_mean_variance == pytest.approx(score, abs=1e-10)
    assert decision.active_mean_variance == pytest.approx(expected[0][0], abs=1e-10)
    assert decision.changed_robots == (0, 1)
    assert decision.scoring_tick == 40
    assert decision.candidates_evaluated == 9
    assert decision.improvement > 0.1
    assert gp.observation_count == 4
    after = gp.predict(query, variance="latent")
    assert after.mean == pytest.approx(before.mean)
    assert after.variance == pytest.approx(before.variance)


def test_next_absolute_epoch_uses_old_heading_and_keeps_stable_ties():
    active = (((-1.0, 0.0), (2.0, 0.0)), ((-1.0, 3.0), (2.0, 3.0)))
    gp = ExactGP(length_scale=0.3, noise_variance=0.01)
    query = np.array([[0.0, 0.026], [0.0, 3.026]])
    decision = plan_benchmark_adaptive(
        gp,
        query,
        [[0.0, 0.0], [0.0, 3.0]],
        [np.pi / 2, np.pi / 2],
        active,
        current_tick=9,
        deadline_tick=100,
        sensing_ticks=10,
        settings=BenchmarkGateSettings((-3.0, 3.0, -2.0, 5.0), 0.1),
    )
    # Every proposed line reaches the same first-step sites: translation happens
    # before turning. Scoring ray endpoints or a whole extra epoch breaks this.
    assert decision.chosen_mean_variance == pytest.approx(_dense_variance(query, query).mean())
    assert decision.scoring_tick == 10
    assert decision.candidates_evaluated == 81
    assert decision.chosen_paths == active
    assert decision.changed_robots == ()
    assert decision.improvement == 0.0
    assert not hasattr(decision, "warning")
    assert not hasattr(decision, "target_margin")


def test_no_remaining_acquisition_retains_routes_without_fantasy_samples():
    active = (((-1.0, 0.0), (2.0, 0.0)), ((-1.0, 3.0), (2.0, 3.0)))
    for current, deadline in ((8, 9), (10, 10)):
        decision = plan_benchmark_adaptive(
            ExactGP(),
            [[0.0, 0.0]],
            [[0.0, 0.0], [0.0, 3.0]],
            [0.0, 0.0],
            active,
            current_tick=current,
            deadline_tick=deadline,
            sensing_ticks=10,
            settings=BenchmarkGateSettings((-3.0, 3.0, -2.0, 5.0), 0.1),
        )
        assert decision.chosen_paths == active
        assert decision.changed_robots == ()
        assert decision.chosen_mean_variance == 1.0
        assert decision.improvement == 0.0
        assert decision.candidates_evaluated == 1
        assert decision.scoring_tick == deadline


def test_joint_planner_rejects_unbounded_search_and_infeasible_state():
    arguments = dict(
        gp=ExactGP(),
        query_points=[[0.0, 0.0]],
        positions=[[0.0, 0.0], [0.0, 3.0]],
        headings=[0.0, 0.0],
        paths=[[[-1.0, 0.0], [2.0, 0.0]], [[-1.0, 3.0], [2.0, 3.0]]],
        current_tick=0,
        deadline_tick=10,
        sensing_ticks=10,
        settings=BenchmarkGateSettings((-3.0, 3.0, -2.0, 5.0), 0.1),
    )
    for invalid in (
        {"fan_size": 9},
        {"positions": [[0.0, 0.0]]},
        {"positions": [[0.0, 0.0], [0.0, 0.0]]},
        {"current_tick": 11},
        {"sensing_ticks": True},
        {"minimum_improvement": float("nan")},
    ):
        with pytest.raises(ValueError):
            plan_benchmark_adaptive(**(arguments | invalid))
