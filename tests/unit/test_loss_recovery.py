"""Measurement-loss action selection through the approved mission interface."""

import numpy as np
import pytest

from attain_sampling.sim.mapping import MappingConfig
from attain_sampling.sim.recovery import RecoveryMission, RecoverySettings


def config(**changes):
    return MappingConfig(
        **dict(
            domain=(20.0, 14.0),
            robot_count=2,
            duration_s=20.0,
            dt=0.5,
            sample_period_s=2.0,
            grid_shape=(12, 8),
            dp_grid_shape=(5, 4),
            dp_horizon_steps=2,
            seed=1301,
            noise_std=0.15,
            dropout_prob=0.0,
            drift_strength=0.0,
            max_speed=2.0,
            min_separation=2.0,
            model="holonomic",
            controller="filter",
            gp_backend="exact",
            length_scale=3.0,
            signal_variance=1.0,
            target_mean_variance=0.1779786077640211,
        )
        | changes
    )


def run(method, **changes):
    return RecoveryMission(
        config(**changes), RecoverySettings(method=method, fixed_delay_s=0.05)
    ).finish()


@pytest.mark.parametrize("method", ["loss_joint", "loss_receipt"])
def test_loss_search_preserves_ordinary_actions_until_a_loss_is_observed(method):
    ordinary = run("B2")
    result = run(method)
    assert result["samples"] == ordinary["samples"]
    np.testing.assert_array_equal(
        [m["positions"] for m in result["motion"]],
        [m["positions"] for m in ordinary["motion"]],
    )
    assert all(not d["search_invoked"] for d in result["decisions"])
    assert result["summary"]["mean_variance"] == ordinary["summary"]["mean_variance"]


@pytest.mark.parametrize("method", ["loss_joint", "loss_receipt"])
def test_loss_search_uses_observed_receipts_and_keeps_the_original_budget(method):
    result = run(method, dropout_prob=1.0)
    assert result["status"] == "completed"
    assert result["summary"]["completion_time_s"] == 20.0
    assert result["summary"]["samples_attempted"] == 22
    assert result["summary"]["samples_received"] == 0
    assert result["summary"]["mean_variance"] == 1.0
    for decision in result["decision_details"]:
        assert decision["search_invoked"]
        assert decision["warning"] is None
        assert decision["base_forecast"] is decision["selected_forecast"] is None
        table = decision["table"]
        assert table["mode"] == "receipt_one_interval"
        assert table["past_received"] == 0
        assert table["past_attempted"] == decision["request_tick"] // 2 + 2
        assert len(table["candidates"]) <= 17
        assert table["objective"] == (
            "receipt_weighted" if method == "loss_receipt" else "all_received"
        )
        assert sum(table["subset_weights"]) == pytest.approx(1.0)


def test_receipt_objective_can_choose_a_different_pair_from_identical_information():
    # Preserved development state h06 at tick zero: only one of two readings arrived.
    outputs = []
    for method in ("loss_joint", "loss_receipt"):
        outputs.append(
            RecoveryMission(
                config(seed=1486, dropout_prob=0.25),
                RecoverySettings(
                    method=method,
                    fixed_delay_s=0.05,
                    initial_positions=((18.892069, 10.725427), (14.504445, 1.847951)),
                ),
            ).finish()
        )
    joint, receipt = [r["decision_details"][0] for r in outputs]
    assert joint["request_observations"] == receipt["request_observations"] == 1
    assert joint["table"]["candidates"] == receipt["table"]["candidates"]
    assert receipt["table"]["subset_weights"] == pytest.approx([0.3, 0.2, 0.2, 0.3])
    assert joint["selected_index"] == 0
    assert receipt["selected_index"] == 13
    assert joint["selected_action"] != receipt["selected_action"]
    assert outputs[0]["samples"][:2] == outputs[1]["samples"][:2]


@pytest.mark.parametrize("method", ["loss_joint", "loss_receipt"])
def test_loss_search_rejects_completed_over_budget_outputs_without_extra_samples(
    method, monkeypatch
):
    from itertools import count

    from attain_sampling.sim import recovery

    monkeypatch.setattr(recovery, "perf_counter", count(step=0.001).__next__)
    result = RecoveryMission(
        config(dropout_prob=1.0),
        RecoverySettings(method=method, acceptance_budget_s=0.0005),
    ).finish()
    assert all(
        d["search_invoked"] and d["status"] == "budget_rejected" for d in result["decisions"]
    )
    assert result["summary"]["completion_time_s"] == 20.0
    assert result["summary"]["samples_attempted"] == 22
    assert result["summary"]["path_length"] == 0.0


@pytest.mark.parametrize("method", ["loss_joint", "loss_receipt"])
def test_loss_search_cannot_activate_at_its_expired_sensing_epoch(method):
    result = RecoveryMission(
        config(dropout_prob=1.0),
        RecoverySettings(method=method, fixed_delay_s=2.0, acceptance_budget_s=None),
    ).finish()
    assert all(d["status"] == "expired" for d in result["decisions"])
    assert result["summary"]["samples_attempted"] == 22
    assert result["summary"]["path_length"] == 0.0
