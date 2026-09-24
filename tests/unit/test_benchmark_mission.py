"""Native mission integration: fixed clocks, delay delivery, and received belief."""

from itertools import count

import numpy as np
import pytest

from attain_sampling.integrations.benchmark import EpochMeasurementBridge, MeasurementReceipt
from attain_sampling.sim import benchmark_recovery
from attain_sampling.sim.benchmark_recovery import (
    BenchmarkMissionSettings,
    BenchmarkRecoveryMission,
)


def mission(settings, **kwargs):
    xx, yy = np.meshgrid(np.linspace(0, 20, 6), np.linspace(0, 14, 4))
    return BenchmarkRecoveryMission(
        settings,
        positions=np.array([[2.0, 4.0], [2.0, 10.0]]),
        headings=np.zeros(2),
        paths=np.array([[[2.0, 4.0], [18.0, 4.0]], [[2.0, 10.0], [18.0, 10.0]]]),
        query=np.column_stack((xx.ravel(), yy.ravel())),
        field_values=lambda xy: np.sin(xy[:, 0] / 3) + np.cos(xy[:, 1] / 4),
        **kwargs,
    )


def test_planning_delay_preserves_old_route_motion_and_sensing(monkeypatch):
    monkeypatch.setattr(benchmark_recovery, "perf_counter", count(step=0.25).__next__)
    run = mission(BenchmarkMissionSettings(deadline_ticks=40))
    result = run.finish()
    first = result["decisions"][0]
    assert first["activation_tick"] == first["delivered_tick"] == 3
    assert first["charged_delay_s"] == pytest.approx(0.3)
    np.testing.assert_allclose(
        [frame["predicted_positions"] for frame in result["motion"][:3]],
        [[[2.026, 4], [2.026, 10]], [[2.052, 4], [2.052, 10]], [[2.078, 4], [2.078, 10]]],
        atol=1e-12,
    )
    assert [r["acquired_ns"] for r in result["receipts"]] == [
        0,
        0,
        2_000_000_000,
        2_000_000_000,
        4_000_000_000,
        4_000_000_000,
    ]
    assert result["summary"]["tick"] == 40
    assert result["settings"]["target"] == 0.1779786077640211
    result["summary"]["tick"] = -1
    assert run.finish()["summary"]["tick"] == 40


def test_expired_plan_is_discarded_without_extending_mission(monkeypatch):
    monkeypatch.setattr(benchmark_recovery, "perf_counter", count(step=0.25).__next__)
    result = mission(BenchmarkMissionSettings(deadline_ticks=40, added_latency_s=2.1)).finish()
    assert result["decisions"][0]["outcome"] == "expired"
    assert result["decisions"][0]["delivered_tick"] == 24
    assert result["summary"]["activated_plans"] == 0
    assert result["summary"]["observation_count"] == 6
    assert result["summary"]["time_s"] == 4.0
    assert all(frame["paths"] == result["initial_paths"] for frame in result["motion"])


def test_execution_hold_and_missing_measurement_keep_original_budget():
    result = mission(
        BenchmarkMissionSettings(method="fixed_route", deadline_ticks=40),
        motion_holds=frozenset(range(11, 21)),
        measurement_losses=frozenset({(20, 0)}),
    ).finish()
    assert result["summary"]["observation_count"] == 5
    assert result["summary"]["gate_holds"] == 10
    assert result["decisions"] == []
    np.testing.assert_allclose(result["motion"][19]["predicted_positions"], [[2.26, 4], [2.26, 10]])
    assert [(r["robot"], r["acquired_ns"]) for r in result["receipts"]] == [
        (0, 0),
        (1, 0),
        (1, 2_000_000_000),
        (0, 4_000_000_000),
        (1, 4_000_000_000),
    ]


def test_planning_copy_cannot_consume_a_real_measurement_epoch():
    bridge = EpochMeasurementBridge(
        robots=1,
        sensing_period_ns=10,
        deadline_ns=20,
        query=np.array([[0.0, 0.0], [1.0, 1.0]]),
        length_scale=3.0,
        signal_variance=1.0,
        noise_variance=0.0225,
    )
    bridge.ingest(MeasurementReceipt(0, 0, 0, (0.0, 0.0), 1.0))
    before = bridge.read()
    hypothetical = bridge.copy_belief()
    hypothetical.update(np.array([[1.0, 1.0]]), np.array([20.0]))
    assert bridge.read() == before
    bridge.ingest(MeasurementReceipt(0, 10, 10, (1.0, 1.0), 2.0))
    assert bridge.read().observation_count == 2


def test_adaptive_replans_without_using_the_mission_target(monkeypatch):
    results = []
    for target in (0.0, 1.0):
        monkeypatch.setattr(benchmark_recovery, "perf_counter", count(step=0.25).__next__)
        results.append(
            mission(
                BenchmarkMissionSettings(method="native_adaptive", deadline_ticks=40, target=target)
            ).finish()
        )
    assert results[0]["motion"] == results[1]["motion"]
    for result in results:
        assert result["summary"]["observation_count"] == 6
        assert result["summary"]["time_s"] == 4.0
        assert result["decisions"][0]["activation_tick"] == 3
        assert result["decisions"][0]["plan"]["scoring_tick"] == 20
        assert result["decisions"][0]["plan"]["candidates_evaluated"] == 81
        assert all("warning" not in decision["plan"] for decision in result["decisions"])


def test_adaptive_expiry_uses_the_same_mission_clock(monkeypatch):
    monkeypatch.setattr(benchmark_recovery, "perf_counter", count(step=0.25).__next__)
    result = mission(
        BenchmarkMissionSettings(method="native_adaptive", deadline_ticks=40, added_latency_s=2.1)
    ).finish()
    assert result["decisions"][0]["outcome"] == "expired"
    assert result["summary"]["activated_plans"] == 0
    assert result["summary"]["observation_count"] == 6
    assert all(frame["paths"] == result["initial_paths"] for frame in result["motion"])
