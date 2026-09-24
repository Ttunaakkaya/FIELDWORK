"""Final-study timing controls and frozen-protocol integrity boundaries."""

import importlib.util
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.sim import benchmark_recovery
from attain_sampling.sim.benchmark_profile import benchmark_field
from attain_sampling.sim.benchmark_recovery import (
    BenchmarkMissionSettings,
    BenchmarkRecoveryMission,
)

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "final_study_runner", ROOT / "scripts/run_final_benchmark.py"
)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_fixed_delay_charges_selected_schedule_but_records_actual_computation(monkeypatch):
    monkeypatch.setattr(benchmark_recovery, "perf_counter", count(step=4.0).__next__)
    profile = runner.make_profile(0, fresh=False, horizon=1)
    profile["deadline_ticks"] = 20
    record = runner.run_one(profile, "native_adaptive", 0.15)
    assert record["status"] == "completed"
    event = record["decisions"][0]
    assert event["compute_s"] == 4.0
    assert event["activation_tick"] == event["delivered_tick"] == 2
    assert event["decision_delay_s"] == 0.15
    assert event["charged_delay_s"] == pytest.approx(0.2)
    assert event["outcome"] not in ("over_budget", "expired")
    assert record["summary"]["observation_count"] == 4
    assert record["summary"]["time_s"] == 2.0


def test_measured_delay_does_not_use_fixed_diagnostic_clock(monkeypatch):
    monkeypatch.setattr(benchmark_recovery, "perf_counter", count(step=4.0).__next__)
    profile = runner.make_profile(0, fresh=False, horizon=1)
    profile["deadline_ticks"] = 20
    record = runner.run_one(profile, "native_adaptive", None)
    assert record["decisions"][0]["outcome"] == "deadline_expired"
    assert record["summary"]["activated_plans"] == 0
    assert record["summary"]["observation_count"] == 4


def test_midmission_failure_retains_actual_prefix(monkeypatch):
    original = BenchmarkRecoveryMission.advance

    def fail_on_fourth_tick(self):
        if self.read().tick == 3:
            raise RuntimeError("injected execution failure")
        return original(self)

    monkeypatch.setattr(BenchmarkRecoveryMission, "advance", fail_on_fourth_tick)
    profile = runner.make_profile(0, fresh=False, horizon=1)
    record = runner.run_one(profile, "fixed_route", None)
    assert record["status"] == "failed"
    assert record["summary"]["target_met"] is False
    assert len(record["motion"]) == 3
    assert record["summary"]["tick"] == 3
    assert len(record["receipts"]) == 2
    assert "injected execution failure" in record["failure"]


def test_completed_fixed_route_profile_retains_actual_receipts_and_field():
    profile = runner.make_profile(1, fresh=False, horizon=1)
    profile["deadline_ticks"] = 20
    record = runner.run_one(profile, "fixed_route", None)
    assert record["status"] == "completed"
    assert record["summary"]["observation_count"] == 4
    assert record["decisions"] == []
    times = [r["acquired_ns"] for r in record["receipts"]]
    assert times == [0, 0, 2_000_000_000, 2_000_000_000]
    assert record["profile"]["initial_headings"][0] > 3.0


def test_runner_retains_failure_instead_of_dropping_case():
    profile = runner.make_profile(0, fresh=False, horizon=1)
    profile["initial_positions"][0][0] = 100.0
    record = runner.run_one(profile, "fixed_route", None)
    assert record["status"] == "failed"
    assert record["summary"]["target_met"] is False
    assert "ValueError" in record["failure"]


def test_frozen_source_drift_is_rejected_before_creating_output(tmp_path, monkeypatch):
    import json

    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"source_hashes": {"not-current": "0"}}))
    protocol.with_suffix(".sha256").write_text(runner.digest(protocol))
    out = tmp_path / "run"
    monkeypatch.setattr(runner, "frozen_source_hashes", lambda: {"current": "1"})
    with pytest.raises(ValueError, match="Source differs"):
        runner.execute(protocol, out)
    assert not out.exists()


def test_shared_sensor_field_handles_empty_points_and_rejects_nonfinite_spec():
    field = {"offset": [0.0, 0.0], "components": [[1.0, 1.0, 0.0, 0.0]]}
    np.testing.assert_allclose(benchmark_field(np.array([[np.pi / 2, 3.0]]), field), [1.0])
    assert benchmark_field(np.empty((0, 2)), field).shape == (0,)
    field["components"][0][0] = float("nan")
    with pytest.raises(ValueError, match="Invalid finite"):
        benchmark_field(np.zeros((1, 2)), field)


@pytest.mark.parametrize("delay", [-1, True, float("nan"), float("inf")])
def test_invalid_fixed_delay_is_rejected(delay):
    with pytest.raises(ValueError, match="fixed_delay_s"):
        BenchmarkMissionSettings(fixed_delay_s=delay)


def test_always_on_search_can_act_when_target_warning_is_false():
    settings = BenchmarkMissionSettings(
        method="native_always",
        target=1.0,
        deadline_ticks=40,
        fixed_delay_s=0.1,
        gate=BenchmarkGateSettings((0.0, 20.0, 0.0, 14.0), 1.0),
    )
    mission = BenchmarkRecoveryMission(
        settings,
        positions=np.array([[2.0, 4.0], [2.0, 10.0]]),
        headings=np.zeros(2),
        paths=np.array([[[2.0, 4.0], [18.0, 4.0]], [[2.0, 10.0], [18.0, 10.0]]]),
        query=np.array([[2.0, 2.0], [2.0, 12.0], [3.0, 3.0], [3.0, 11.0]]),
        field_values=lambda xy: np.sin(xy[:, 0]),
    )
    result = mission.finish()
    assert all(not d["plan"]["warning"] for d in result["decisions"])
    assert result["summary"]["activated_plans"] > 0
    assert result["summary"]["time_s"] == 4.0
