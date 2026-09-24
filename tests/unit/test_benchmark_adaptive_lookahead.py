"""Optional ordinary-planner horizons agree with an independent covariance oracle."""

from itertools import product

import numpy as np
import pytest

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.gp.exact import ExactGP
from attain_sampling.planning.benchmark_adaptive import plan_benchmark_adaptive


def _acquisitions(lines, positions, current, scoring, sensing):
    points = np.array(positions, dtype=float)
    headings = np.zeros(2)
    samples = []
    for tick in range(current + 1, scoring + 1):
        for robot, (start, end) in enumerate(lines):
            angle = np.arctan2(end[1] - start[1], end[0] - start[0])
            offset = points[robot] - start
            cross = -np.sin(angle) * offset[0] + np.cos(angle) * offset[1]
            reference = float(np.float32(angle - np.arctan(cross / 0.2)))
            error = reference - np.arctan2(np.sin(headings[robot]), np.cos(headings[robot]))
            if error > np.pi:
                error -= 2 * np.pi
            elif error < -np.pi:
                error += 2 * np.pi
            points[robot] += 0.026 * np.array([np.cos(headings[robot]), np.sin(headings[robot])])
            headings[robot] += 0.1 * np.clip(10 * error, -1.3, 1.3)
        assert np.all(points >= [-3, -2]) and np.all(points <= [3, 5])
        assert np.linalg.norm(points[0] - points[1]) > 0.1
        if tick % sensing == 0:
            samples.extend(points.copy())
    return np.asarray(samples)


def _dense_mean(query, observations):
    def kernel(a, b):
        return np.exp(-0.5 * np.sum(((a[:, None] - b[None, :]) / 0.3) ** 2, axis=-1))

    cross = kernel(query, observations)
    system = kernel(observations, observations) + (0.01 + 1e-10) * np.eye(len(observations))
    return float(np.mean(1 - np.sum(cross * np.linalg.solve(system, cross.T).T, axis=1)))


@pytest.mark.parametrize(("lookahead", "deadline", "scoring"), [(2, 100, 40), (3, 45, 45)])
def test_optional_horizon_matches_independent_sites_and_dense_gp(lookahead, deadline, scoring):
    positions = np.array([[0.0, 0.0], [0.0, 3.0]])
    active = (((0.0, 0.0), (2.0, 0.0)), ((0.0, 3.0), (2.0, 3.0)))
    observed = np.array([[0.2, 0.0], [0.5, 0.0], [0.2, 3.0], [0.5, 3.0]])
    query = np.array([[0.0, -0.4], [-0.4, -0.4], [0.0, 2.6], [-0.4, 2.6]])
    gp = ExactGP(length_scale=0.3, noise_variance=0.01)
    gp.update(observed, [1.0, 2.0, 3.0, 4.0])
    before = gp.predict(query, variance="latent")
    length = np.hypot(6.0, 7.0)
    choices = [
        [line, ((0.0, y), (length, y)), ((0.0, y), (-length, y))]
        for line, y in zip(active, (0.0, 3.0), strict=True)
    ]
    scores = [
        (
            _dense_mean(
                query, np.vstack((observed, _acquisitions(pair, positions, 3, scoring, 20)))
            ),
            pair,
        )
        for pair in product(*choices)
    ]
    expected, lines = min(scores, key=lambda item: item[0])
    result = plan_benchmark_adaptive(
        gp,
        query,
        positions,
        [0.0, 0.0],
        active,
        current_tick=3,
        deadline_tick=deadline,
        sensing_ticks=20,
        settings=BenchmarkGateSettings((-3.0, 3.0, -2.0, 5.0), 0.1),
        fan_size=2,
        lookahead_epochs=lookahead,
    )
    assert result.scoring_tick == scoring
    assert result.candidates_evaluated == 9
    assert result.chosen_mean_variance == pytest.approx(expected, abs=1e-10)
    assert np.asarray(result.chosen_paths) == pytest.approx(np.asarray(lines))
    assert result.active_mean_variance == pytest.approx(scores[0][0], abs=1e-10)
    assert gp.observation_count == 4
    assert gp.predict(query, variance="latent").variance == pytest.approx(before.variance)
    assert not hasattr(result, "target_margin")


@pytest.mark.parametrize("lookahead", [0, 4, -1, 1.5, True])
def test_horizon_search_is_bounded(lookahead):
    with pytest.raises(ValueError, match="lookahead_epochs"):
        plan_benchmark_adaptive(
            ExactGP(),
            [[0.0, 0.0]],
            [[0.0, 0.0], [0.0, 3.0]],
            [0.0, 0.0],
            [[[0.0, 0.0], [1.0, 0.0]], [[0.0, 3.0], [1.0, 3.0]]],
            current_tick=0,
            deadline_tick=100,
            sensing_ticks=20,
            settings=BenchmarkGateSettings((-3.0, 3.0, -2.0, 5.0), 0.1),
            lookahead_epochs=lookahead,
        )
