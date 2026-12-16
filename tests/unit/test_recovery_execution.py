"""Recovery uses the approved complete-tick mission interface."""

import json
from pathlib import Path

import numpy as np
import pytest

from attain_sampling.sim.mapping import MappingConfig
from attain_sampling.sim.recovery import RecoveryMission, RecoverySettings

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures/recovery/verified_fixed_delay.json").read_text()
)


def assert_matches_record(actual, expected):
    """Compare nested records exactly, except for float rounding across platforms."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_matches_record(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_matches_record(left, right)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-12, rel=0)
    else:
        assert actual == expected


def last_of_tied_maxima(values):
    """Resolve exact ties as the recordings did, whatever the CPU's rounding."""
    values = np.asarray(values)
    assert values.ndim == 1
    return np.flatnonzero(values >= values.max() - 1e-12)[-1]


@pytest.mark.parametrize(
    "record", FIXTURE["missions"], ids=lambda r: r["case"]["id"] + "-" + r["method"]
)
def test_recovery_preserves_audited_fixed_delay_missions(record, monkeypatch):
    # The symmetric g07 starts give mirrored goals equal gains. Their computed
    # values differ only in the last bit, and its sign depends on the CPU.
    monkeypatch.setattr(np, "argmax", last_of_tied_maxima)
    raw = dict(record["config"])
    for name in ("domain", "grid_shape", "dp_grid_shape"):
        raw[name] = tuple(raw[name])
    case = record["case"]
    # The acceptance budget is measured in wall time, so a slow machine would
    # reject plans that the recorded missions accepted.
    settings = RecoverySettings(
        method=record["method"],
        fixed_delay_s=0.05,
        acceptance_budget_s=None,
        initial_positions=tuple(tuple(p) for p in case["starts"]),
    )
    mission = RecoveryMission(MappingConfig(**raw), settings)
    assert mission.read().time_s == 0.0
    assert mission.advance().time_s == 0.5
    result = mission.finish()
    assert result["status"] == "completed"
    np.testing.assert_allclose(
        [m["positions"] for m in result["motion"]], record["positions"], atol=1e-12, rtol=0
    )
    assert_matches_record(result["samples"], record["samples"])
    assert_matches_record(result["summary"]["mean_variance"], record["mean_variance"])
    assert_matches_record([d["selected_action"] for d in result["decisions"]], record["actions"])
    assert [d["search_invoked"] for d in result["decisions"]] == record["searches"]
    assert mission.read().time_s == 20.0
    assert mission.advance() == mission.read()
    assert mission.finish() == result


@pytest.mark.parametrize(
    "change", [{"model": "usv"}, {"duration_s": 22.0}, {"target_mean_variance": None}]
)
def test_recovery_rejects_unsupported_mission_contract_before_execution(change):
    raw = dict(FIXTURE["missions"][0]["config"])
    raw.update(change)
    for name in ("domain", "grid_shape", "dp_grid_shape"):
        raw[name] = tuple(raw[name])
    with pytest.raises(ValueError, match="Recovery"):
        RecoveryMission(MappingConfig(**raw))


@pytest.mark.parametrize(
    "settings",
    [
        RecoverySettings(fixed_delay_s=-0.1),
        RecoverySettings(fixed_delay_s=float("nan")),
        RecoverySettings(acceptance_budget_s=float("inf")),
        RecoverySettings(initial_positions=((0.0, 0.0), (0.0, 0.0))),
        RecoverySettings(initial_positions=((-1.0, 1.0), (3.0, 5.0))),
        RecoverySettings(disturbance_ticks=(20, 10)),
    ],
)
def test_recovery_rejects_invalid_clock_or_initial_state(settings):
    raw = dict(FIXTURE["missions"][0]["config"])
    for name in ("domain", "grid_shape", "dp_grid_shape"):
        raw[name] = tuple(raw[name])
    with pytest.raises(ValueError, match="Recovery"):
        RecoveryMission(MappingConfig(**raw), settings)


def nominal_config():
    raw = dict(FIXTURE["missions"][0]["config"], drift_strength=0.0)
    for name in ("domain", "grid_shape", "dp_grid_shape"):
        raw[name] = tuple(raw[name])
    return MappingConfig(**raw)


def test_recovery_delivers_measured_decisions_without_rounding_the_clock(monkeypatch):
    from itertools import count

    from attain_sampling.sim import recovery

    monkeypatch.setattr(recovery, "perf_counter", count(step=0.001).__next__)
    mission = RecoveryMission(nominal_config(), RecoverySettings(method="B2"))
    view = mission.advance()
    np.testing.assert_allclose(view.positions, [[2.998, 2.45], [2.998, 9.45]], atol=1e-12)


def test_over_budget_recovery_keeps_original_clock_and_rejects_finished_output(monkeypatch):
    from itertools import count

    from attain_sampling.sim import recovery

    monkeypatch.setattr(recovery, "perf_counter", count(step=0.001).__next__)
    mission = RecoveryMission(
        nominal_config(), RecoverySettings(method="B2", acceptance_budget_s=0.0005)
    )
    result = mission.finish()
    assert result["summary"]["completion_time_s"] == 20.0
    assert result["summary"]["samples_attempted"] == 22
    rejected = [event for event in result["decision_events"] if event["kind"] == "budget_rejected"]
    assert len(rejected) == 10
    assert rejected[0]["time_s"] == pytest.approx(0.001)
    np.testing.assert_allclose(result["motion"][-1]["positions"], [[2, 2.45], [2, 9.45]])


def test_expiry_wins_when_recovery_arrives_at_the_next_sampling_epoch():
    mission = RecoveryMission(nominal_config(), RecoverySettings(method="B2", fixed_delay_s=2.0))
    result = mission.finish()
    assert all(decision["status"] == "expired" for decision in result["decisions"])
    assert [
        event["time_s"] for event in result["decision_events"] if event["kind"] == "expired"
    ] == list(range(2, 21, 2))
    np.testing.assert_allclose(result["motion"][-1]["positions"], [[2, 2.45], [2, 9.45]])


def test_failed_recovery_keeps_decision_history_and_only_received_belief(monkeypatch):
    from attain_sampling.gp.exact import ExactGP

    update = ExactGP.update

    def reject_second_batch(self, x, y):
        if self.observation_count >= 2:
            raise FloatingPointError("injected numerical update rejection")
        return update(self, x, y)

    monkeypatch.setattr(ExactGP, "update", reject_second_batch)
    result = RecoveryMission(
        nominal_config(), RecoverySettings(method="B2", fixed_delay_s=0.05)
    ).finish()
    assert result["status"] == "failed"
    assert result["summary"]["completion_time_s"] == 2.0
    assert result["summary"]["samples_received"] == 4
    assert result["summary"]["samples_assimilated"] == 2
    assert len(result["decision_details"]) == 1
    assert result["decisions"][0]["status"] == "activated"
    assert [e["kind"] for e in result["decision_events"]] == ["requested", "activated"]


def test_monitor_only_pays_delay_but_keeps_ordinary_b2_actions():
    expected = RecoveryMission(
        nominal_config(), RecoverySettings(method="B2", fixed_delay_s=0.05)
    ).finish()
    observed = RecoveryMission(
        nominal_config(), RecoverySettings(method="monitor_only", fixed_delay_s=0.05)
    ).finish()
    assert observed["samples"] == expected["samples"]
    assert [d["selected_action"] for d in observed["decisions"]] == [
        d["selected_action"] for d in expected["decisions"]
    ]
    assert all(d["warning"] is not None and not d["search_invoked"] for d in observed["decisions"])
    assert [d["activation_time_s"] for d in observed["decisions"]] == [
        t + 0.05 for t in range(0, 20, 2)
    ]


@pytest.mark.parametrize("remainder", [False, True])
def test_rejected_split_control_retains_attempt_and_exact_reached_state(monkeypatch, remainder):
    from attain_sampling.sim import mapping

    advance = mapping._advance

    def reject(positions, headings, targets, config, tick, **kwargs):
        output = advance(positions, headings, targets, config, tick, **kwargs)
        if (
            kwargs.get("phase") == "execution"
            and tick == 5
            and ("duration_s" in kwargs) == remainder
        ):
            event = kwargs["control_events"][-1]
            event.update(accepted=False, reason="injected control rejection")
            raise mapping.ControlFailure(event)
        return output

    monkeypatch.setattr(mapping, "_advance", reject)
    mission = RecoveryMission(nominal_config(), RecoverySettings(method="B2", fixed_delay_s=0.05))
    result = mission.finish()
    time_s = 2.05 if remainder else 2.0
    assert result["status"] == "failed"
    assert mission.read().time_s == pytest.approx(time_s)
    assert result["summary"]["completion_time_s"] == pytest.approx(time_s)
    assert result["failure"]["last_executed_time_s"] == pytest.approx(time_s)
    np.testing.assert_array_equal(mission.read().positions, result["motion"][-1]["positions"])
    assert result["controls"][-1]["reason"] == "injected control rejection"
    assert result["summary"]["samples_attempted"] == 4
    assert len(result["motion"][-1].get("pieces", [])) == (1 if remainder else 0)
    route = np.asarray([row["positions"] for row in result["motion"]])
    assert result["summary"]["path_length"] == pytest.approx(
        np.linalg.norm(np.diff(route, axis=0), axis=2).sum()
    )


def test_rejected_recovery_preview_retains_attempt_and_planning_cost(monkeypatch):
    from attain_sampling.sim import mapping

    preview = mapping._preview

    def reject(*args, **kwargs):
        preview(*args, **kwargs)
        event = kwargs["control_events"][-1]
        event.update(accepted=False, reason="injected preview rejection")
        raise mapping.ControlFailure(event)

    monkeypatch.setattr(mapping, "_preview", reject)
    mission = RecoveryMission(nominal_config(), RecoverySettings(method="B2"))
    result = mission.finish()
    assert result["status"] == "failed"
    assert result["controls"][-1]["reason"] == "injected preview rejection"
    assert result["summary"]["planning_s"] > 0
    assert result["summary"]["completion_time_s"] == mission.read().time_s == 0
    assert result["summary"]["path_length"] == 0


def test_failed_recovery_counts_bent_motion_before_rejected_measurement(monkeypatch):
    from attain_sampling.gp.exact import ExactGP

    update = ExactGP.update

    def reject(self, x, y):
        if self.observation_count >= 16:
            raise FloatingPointError("injected late measurement rejection")
        return update(self, x, y)

    monkeypatch.setattr(ExactGP, "update", reject)
    raw = dict(FIXTURE["missions"][0]["config"])
    for name in ("domain", "grid_shape", "dp_grid_shape"):
        raw[name] = tuple(raw[name])
    result = RecoveryMission(
        MappingConfig(**raw),
        RecoverySettings(method="B2", fixed_delay_s=0.05, initial_positions=((1.5, 3), (1.5, 11))),
    ).finish()
    distance = np.zeros(2)
    for previous, current in zip(result["motion"], result["motion"][1:], strict=False):
        pieces = current.get("pieces") or [
            {"positions_before": previous["positions"], "positions_after": current["positions"]}
        ]
        for piece in pieces:
            distance += np.linalg.norm(
                np.asarray(piece["positions_after"]) - piece["positions_before"], axis=1
            )
    assert result["status"] == "failed"
    np.testing.assert_allclose(result["summary"]["path_length_per_robot"], distance, atol=1e-12)
    assert result["frames"][-1]["path_length"] == pytest.approx(sum(distance))
