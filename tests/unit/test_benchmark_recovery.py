"""Native route forecasts retain the mission's clock, constraints and GP belief."""

import numpy as np
import pytest

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.gp.exact import ExactGP
from attain_sampling.planning.benchmark_recovery import (
    forecast_benchmark_routes,
    plan_benchmark_recovery,
)


def test_forecast_uses_only_future_absolute_sensing_ticks_and_native_positions():
    gp = ExactGP(length_scale=0.5, noise_variance=0.1)
    gp.update(np.array([[-1.0, 0.0]]), np.array([2.0]))
    query = np.array([[0.2, 0.0], [0.7, 0.0]])
    before = gp.predict(query, variance="latent")
    result = forecast_benchmark_routes(
        gp,
        query,
        [[0.0, 0.0]],
        [0.0],
        [[[0.0, 0.0], [2.0, 0.0]]],
        current_tick=3,
        deadline_tick=10,
        sensing_ticks=5,
        target=0.2,
        settings=BenchmarkGateSettings((-2.0, 2.0, -2.0, 2.0), 0.1, max_speed=1.0),
    )
    assert result.sample_ticks == (5, 10)
    assert result.sample_robot_ids == (0, 0)
    assert np.asarray(result.sample_sites) == pytest.approx(query)
    assert result.gate_holds == 0
    # An ordinary posterior update independently checks the label-free forecast.
    posterior = ExactGP(length_scale=0.5, noise_variance=0.1)
    posterior.update(np.vstack(([[-1.0, 0.0]], query)), np.array([2.0, -8.0, 14.0]))
    variance = posterior.predict(query, variance="latent").variance
    assert result.mean_variance == pytest.approx(float(variance.mean()))
    assert result.max_variance == pytest.approx(float(variance.max()))
    assert result.target_margin == pytest.approx(0.2 - variance.mean())
    assert gp.observation_count == 1
    assert gp.predict(query, variance="latent").mean == pytest.approx(before.mean)


def test_boundary_hold_retains_real_repeated_sites_and_turns_do_not_teleport():
    gp = ExactGP()
    settings = BenchmarkGateSettings((0.0, 1.0, -1.0, 1.0), 0.1)
    held = forecast_benchmark_routes(
        gp,
        [[0.5, 0.0]],
        [[0.98, 0.0]],
        [0.0],
        [[[0.98, 0.0], [2.0, 0.0]]],
        current_tick=0,
        deadline_tick=10,
        sensing_ticks=5,
        target=0.2,
        settings=settings,
    )
    assert held.gate_holds == 10
    assert held.sample_sites == ((0.98, 0.0), (0.98, 0.0))
    turning = forecast_benchmark_routes(
        gp,
        [[0.5, 0.0]],
        [[0.0, 0.0]],
        [np.pi / 2],
        [[[0.0, 0.0], [2.0, 0.0]]],
        current_tick=0,
        deadline_tick=1,
        sensing_ticks=1,
        target=0.2,
        settings=settings,
    )
    assert np.asarray(turning.sample_sites) == pytest.approx(np.array([[0.0, 0.026]]))


def test_recovery_improves_redundant_active_route_with_the_same_measurement_budget():
    gp = ExactGP(length_scale=0.3, noise_variance=0.01)
    gp.update(np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]), np.zeros(3))
    active = (((0.0, 0.0), (2.0, 0.0)),)
    decision = plan_benchmark_recovery(
        gp,
        [[0.0, 0.5], [0.0, 1.0]],
        [[0.0, 0.0]],
        [0.0],
        active,
        current_tick=0,
        deadline_tick=40,
        sensing_ticks=10,
        target=0.1,
        settings=BenchmarkGateSettings((-2.0, 2.0, -2.0, 2.0), 0.1),
    )
    assert decision.warning
    assert decision.changed_robot == 0
    assert decision.chosen_paths != active
    assert decision.improvement > 0.1
    assert decision.chosen_forecast.mean_variance < decision.active_forecast.mean_variance
    assert decision.active_forecast.sample_ticks == (10, 20, 30, 40)
    assert decision.chosen_forecast.sample_ticks == decision.active_forecast.sample_ticks
    assert len(decision.chosen_forecast.sample_sites) == 4
    assert decision.candidates_evaluated == 9
    assert decision.elapsed_seconds > 0.0
    assert gp.observation_count == 3


def test_no_future_sample_keeps_exact_active_lines_and_never_repeats_current_epoch():
    active = (((-1.0, 0.0), (2.0, 0.0)), ((-1.0, 1.0), (2.0, 1.0)))
    decision = plan_benchmark_recovery(
        ExactGP(),
        [[0.0, 0.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [0.0, 0.0],
        active,
        current_tick=10,
        deadline_tick=10,
        sensing_ticks=5,
        target=1.0,
        settings=BenchmarkGateSettings((-2.0, 2.0, -2.0, 2.0), 0.1),
    )
    assert decision.chosen_paths == active
    assert decision.changed_robot is None
    assert decision.improvement == 0.0
    assert decision.active_forecast.sample_ticks == ()
    assert decision.active_forecast.sample_sites == ()
    assert decision.chosen_forecast.mean_variance == 1.0
    assert not decision.warning


def test_invalid_clock_or_initial_state_cannot_produce_a_recovery_forecast():
    arguments = dict(
        gp=ExactGP(),
        query_points=[[0.0, 0.0]],
        positions=[[0.0, 0.0]],
        headings=[0.0],
        paths=[[[-1.0, 0.0], [2.0, 0.0]]],
        current_tick=0,
        deadline_tick=10,
        sensing_ticks=5,
        target=0.2,
        settings=BenchmarkGateSettings((-2.0, 2.0, -2.0, 2.0), 0.1),
    )
    for invalid in ({"sensing_ticks": 0}, {"current_tick": 11}, {"current_tick": 0.5}):
        with pytest.raises(ValueError):
            forecast_benchmark_routes(**(arguments | invalid))
    with pytest.raises(ValueError, match="Initial state"):
        forecast_benchmark_routes(**(arguments | {"positions": [[3.0, 0.0]]}))
