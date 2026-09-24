"""Independent contract checks for the charged historical single-USV adapter.

Zero-cost clocks isolate event-order semantics from machine load. They are not
performance measurements and do not support a hard real-time preemption claim.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from attain_sampling.gp.exact import ExactGP
from attain_sampling.sim import replanning_pilot as pilot
from attain_sampling.sim.mapping_config import MappingConfig


@pytest.fixture
def cfg() -> pilot.PilotConfig:
    return pilot.PilotConfig(
        mapping=MappingConfig(
            robot_count=1,
            model="usv_curvature",
            duration_s=8.0,
            sample_period_s=2.0,
            grid_shape=(6, 4),
            seed=1103,
        ),
        request_period_s=5.0,
        release_delay_s=1.5,
        work_budget_s=1.0,
    )


@pytest.fixture
def zero_cost_clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(pilot, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    return now


def _ready(cfg: pilot.PilotConfig):
    state = pilot.initial_state(cfg)
    result = pilot.search(state, cfg, pilot.query_grid(cfg.mapping), "adaptive")
    for _ in range(cfg.delay - 1):
        pilot.advance(state, cfg, nominal=False)
    return result, state, pilot.motion_step(state, cfg, nominal=False)


def test_pending_motion_receipts_and_original_deadline_continue(cfg, zero_cost_clock):
    episode = pilot.run_episode(cfg, "adaptive")
    json.dumps(episode, allow_nan=False)
    assert episode["terminal_tick"] == cfg.end
    assert episode["deadline_s"] == cfg.mapping.duration_s
    assert [p["tick"] for p in episode["trace"]] == list(range(1, cfg.end + 1))
    assert [r["tick"] for r in episode["receipts"]] == list(range(0, cfg.end + 1, cfg.sample))
    assert [e["request_tick"] for e in episode["events"]] == [0, cfg.period]
    assert all(e["activation_tick"] == e["request_tick"] + cfg.delay for e in episode["events"])
    assert all(e["activated"] for e in episode["events"])
    # The second search spans the receipt at six seconds, with control every tick.
    second = episode["events"][1]
    assert any(
        second["request_tick"] < r["tick"] < second["release_tick"] for r in episode["receipts"]
    )
    # Initial service consumes physical travel. Later zero motion can legitimately
    # mean a reached target; it is not evidence that the mission clock paused.
    positions = np.asarray([r["position"] for r in episode["trace"][: cfg.delay]])
    assert np.all(np.linalg.norm(np.diff(positions, axis=0), axis=1) > 0)


def test_delay_changes_activation_but_never_resets_deadline(cfg, zero_cost_clock):
    later = replace(cfg, release_delay_s=2.5, work_budget_s=2.0)
    early_run = pilot.run_episode(cfg, "adaptive")
    later_run = pilot.run_episode(later, "adaptive")
    assert early_run["events"][0]["activation_tick"] == cfg.delay
    assert later_run["events"][0]["activation_tick"] == later.delay
    assert early_run["terminal_tick"] == later_run["terminal_tick"] == cfg.end
    assert early_run["deadline_s"] == later_run["deadline_s"] == cfg.mapping.duration_s
    assert [r["tick"] for r in early_run["receipts"]] == [r["tick"] for r in later_run["receipts"]]


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("late", "late"),
        ("incomplete", "incomplete"),
        ("over_budget", "over_budget"),
        ("stale_position", "stale_state_or_data"),
        ("stale_data", "stale_state_or_data"),
        ("stale_command", "stale_committed_command"),
        ("infeasible", "infeasible"),
        ("nonfinite", "infeasible"),
    ],
)
def test_admission_rejects_invalid_results_without_mutating_incumbent(
    cfg, zero_cost_clock, fault, reason
):
    result, state, committed = _ready(cfg)
    if fault == "late":
        state.tick += 1
    elif fault == "incomplete":
        result["complete"] = False
    elif fault == "over_budget":
        result["work_s"] = cfg.work_budget_s + 1e-6
    elif fault == "stale_position":
        state.positions[0, 0] += 1e-5
    elif fault == "stale_data":
        state.gp.update(state.positions, np.zeros(1))
    elif fault == "stale_command":
        committed = (committed[0] + 1e-5, committed[1], committed[2])
    elif fault == "infeasible":
        result["target"] = np.array([[-1.0, 1.0]])
    elif fault == "nonfinite":
        result["target"] = np.array([[float("nan"), 1.0]])
    fingerprint = state.fingerprint()
    target = state.target.copy()
    assert pilot.admission(result, state, committed, cfg) == (False, reason)
    assert state.fingerprint() == fingerprint
    np.testing.assert_array_equal(state.target, target)
    pilot.advance(state, cfg, nominal=False)
    assert np.all(np.isfinite(state.positions))
    np.testing.assert_array_equal(state.target, target)


def test_rejected_and_admission_overrun_results_keep_executable_fallback(
    cfg, zero_cost_clock, monkeypatch
):
    ordinary = pilot.admission

    def slow_admission(*args, **kwargs):
        result = ordinary(*args, **kwargs)
        zero_cost_clock[0] += cfg.mapping.dt + 0.01
        return result

    monkeypatch.setattr(pilot, "admission", slow_admission)
    episode = pilot.run_episode(cfg, "adaptive")
    original = pilot.initial_state(cfg).target[0]
    assert all(e["reason"] == "admission_overrun" and not e["activated"] for e in episode["events"])
    assert all(e["admission_s"] > cfg.mapping.dt for e in episode["events"])
    assert episode["terminal_tick"] == cfg.end
    for record in episode["trace"]:
        np.testing.assert_array_equal(record["target"], original)


def test_long_admission_overrun_blocks_next_request_without_pausing_mission(
    cfg, zero_cost_clock, monkeypatch
):
    original = pilot.admission

    def very_slow_admission(*args, **kwargs):
        result = original(*args, **kwargs)
        zero_cost_clock[0] += cfg.request_period_s + cfg.mapping.dt
        return result

    monkeypatch.setattr(pilot, "admission", very_slow_admission)
    episode = pilot.run_episode(cfg, "adaptive")
    assert len(episode["events"]) == 1
    assert episode["events"][0]["reason"] == "admission_overrun"
    assert not episode["events"][0]["activated"]
    assert episode["terminal_tick"] == cfg.end
    assert [r["tick"] for r in episode["receipts"]] == list(range(0, cfg.end + 1, cfg.sample))


def test_loss_during_pending_search_rejects_stale_belief(cfg, zero_cost_clock):
    cfg = replace(cfg, mapping=replace(cfg.mapping, dropout_prob=1.0))
    episode = pilot.run_episode(cfg, "adaptive")
    assert episode["events"][0]["activated"]
    assert episode["events"][1]["reason"] == "stale_state_or_data"
    assert not episode["events"][1]["activated"]
    assert [r["received"] for r in episode["receipts"]] == [True, False, False, False, False]
    assert episode["samples_received"] == 1
    assert episode["terminal_tick"] == cfg.end


def test_disturbance_during_search_rejects_changed_state(cfg, zero_cost_clock):
    cfg = replace(cfg, mapping=replace(cfg.mapping, drift_strength=0.25), shock_probability=1.0)
    episode = pilot.run_episode(cfg, "adaptive")
    assert all(not e["activated"] for e in episode["events"])
    assert episode["events"][0]["reason"] == "stale_state_or_data"
    assert episode["terminal_tick"] == cfg.end


def test_last_reserved_interval_disturbance_rejects_committed_command(
    cfg, zero_cost_clock, monkeypatch
):
    cfg = replace(cfg, mapping=replace(cfg.mapping, drift_strength=0.25))
    original = pilot.indexed_normal

    def last_tick_shock(seed, robot, tick, *, stream):
        if stream == "pilot-shock":
            return -10.0 if tick == cfg.delay else 10.0
        return original(seed, robot, tick, stream=stream)

    monkeypatch.setattr(pilot, "indexed_normal", last_tick_shock)
    result, state, committed = _ready(cfg)
    assert state.fingerprint() == result["validation"].fingerprint()
    assert pilot.admission(result, state, committed, cfg) == (False, "stale_committed_command")


def test_nominal_full_adaptive_forecast_matches_execution(cfg, zero_cost_clock):
    grid = pilot.query_grid(cfg.mapping)
    predicted = pilot.continuation(pilot.initial_state(cfg), cfg, grid)
    episode = pilot.run_episode(cfg, "adaptive")
    assert all(e["activated"] for e in episode["events"])
    assert predicted["trace"] == episode["trace"]
    assert predicted["state"].receipts == episode["receipts"]
    assert predicted["state"].tick == episode["terminal_tick"]
    assert predicted["cost"] == pytest.approx(episode["terminal_variance"], abs=1e-14)


@pytest.mark.parametrize(
    ("tick", "expected_steps"),
    [(0, 10), (3, 7), (10, 6), (13, 3)],
)
def test_greedy_target_uses_next_actual_receipt_or_original_deadline(
    cfg, monkeypatch, tick, expected_steps
):
    # With 0.5-second ticks and 5-second sensing, release at 1.5 seconds
    # leaves 3.5 seconds to the actual receipt, not a fresh 5-second window.
    cfg = replace(cfg, mapping=replace(cfg.mapping, sample_period_s=5.0))
    state = pilot.initial_state(cfg)
    state.tick = tick
    calls = []

    def capture_steps(gp, positions, headings, grid, config, steps):
        calls.append(steps)
        return positions.copy()

    monkeypatch.setattr(pilot, "_select_targets", capture_steps)
    pilot.greedy_target(state, cfg, pilot.query_grid(cfg.mapping))
    assert calls == [expected_steps]


def test_nominal_forecasts_never_read_hidden_future_exogenous_values(
    cfg, zero_cost_clock, monkeypatch
):
    cfg = replace(cfg, mapping=replace(cfg.mapping, drift_strength=0.25, dropout_prob=0.4))

    def forbid_hidden_access(*args, **kwargs):
        pytest.fail("nominal forecast accessed future disturbance/loss innovations")

    monkeypatch.setattr(pilot, "indexed_normal", forbid_hidden_access)
    state = pilot.initial_state(cfg)
    pilot.predict_delivery(state, cfg)
    pilot.continuation(state, cfg, pilot.query_grid(cfg.mapping))


def test_forecast_and_candidate_mutation_do_not_change_live_state_or_rng(cfg, zero_cost_clock):
    cfg = replace(
        cfg,
        mapping=replace(cfg.mapping, drift_strength=0.25, dropout_prob=0.4),
        shock_probability=1.0,
    )
    state = pilot.initial_state(cfg)
    before = deepcopy(state)
    rng_before = np.random.get_state()
    executed_before = pilot.motion_step(state, cfg, nominal=False)
    grid = pilot.query_grid(cfg.mapping)
    result = pilot.search(state, cfg, grid, "cheap", exhaustive=True)
    continuation = pilot.continuation(result["delivery"], cfg, grid, result["target"])
    result["delivery"].positions[:] = -100
    result["family"][0][:] = -100
    continuation["state"].gp.update(np.array([[1.0, 1.0]]), np.ones(1))
    assert state.fingerprint() == before.fingerprint()
    assert state.receipts == before.receipts
    np.testing.assert_array_equal(state.gp._y, before.gp._y)
    assert state.gp._factor is before.gp._factor is None
    rng_after = np.random.get_state()
    assert rng_before[0] == rng_after[0] and rng_before[2:] == rng_after[2:]
    np.testing.assert_array_equal(rng_before[1], rng_after[1])
    executed_after = pilot.motion_step(state, cfg, nominal=False)
    for a, b in zip(executed_before[:2], executed_after[:2], strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("method", ["cheap", "random", "rollout", "reuse"])
def test_candidate_comparison_uses_one_delivery_state_and_exact_terminal_covariance(
    cfg, zero_cost_clock, method, monkeypatch
):
    state = pilot.initial_state(cfg)
    grid = pilot.query_grid(cfg.mapping)
    original = pilot.continuation
    evaluations = []

    def record_evaluation(s, c, g, target=None, **kwargs):
        # Reuse may evaluate a prefix then continue its resulting private state.
        # Each candidate's intervention must start at the common delivery state.
        if target is not None:
            evaluations.append((s.fingerprint(), c.end, g.copy(), s.gp.observation_count))
        return original(s, c, g, target, **kwargs)

    monkeypatch.setattr(pilot, "continuation", record_evaluation)
    result = pilot.search(state, cfg, grid, method, exhaustive=True)
    assert len(result["family"]) == 6
    assert len(result["records"]) == 6
    np.testing.assert_array_equal(result["family"][0], result["delivery"].target)
    assert (
        result["remaining_samples"] == cfg.end // cfg.sample - result["delivery"].tick // cfg.sample
    )
    assert len(evaluations) >= 1
    for fingerprint, end, used_grid, received in evaluations:
        assert fingerprint == result["delivery"].fingerprint()
        assert end == cfg.end
        assert received == result["delivery"].gp.observation_count
        np.testing.assert_array_equal(used_grid, grid)
    costs = {r["candidate"]: r["cost"] for r in result["records"]}
    assert costs[result["selected"]] <= costs[0] + 1e-12
    assert costs[result["selected"]] == pytest.approx(min(costs.values()), abs=1e-12)
    for record in result["records"]:
        predicted = original(result["delivery"], cfg, grid, result["family"][record["candidate"]])
        gp = ExactGP(
            length_scale=cfg.mapping.length_scale,
            signal_variance=cfg.mapping.signal_variance,
            noise_variance=cfg.mapping.noise_std**2,
        )
        samples = [r["position"] for r in predicted["state"].receipts if r["received"]]
        gp.update(np.asarray(samples), np.zeros(len(samples)))
        independently_rebuilt = np.mean(gp.predict(grid, variance="latent").variance)
        assert record["cost"] == pytest.approx(independently_rebuilt, abs=1e-12)


def test_incremental_reuse_preserves_ordinary_decision_pending_across_prefix_boundary(
    cfg, zero_cost_clock
):
    # Delivery at 1.5 s, short prefix ends 3.5 s: the request at 3 s has a
    # pending release at 4.5 s, which must survive continuation reuse.
    cfg = replace(cfg, request_period_s=3.0)
    grid = pilot.query_grid(cfg.mapping)
    result = pilot.search(pilot.initial_state(cfg), cfg, grid, "reuse", exhaustive=True)
    for record in result["records"]:
        whole = pilot.continuation(
            result["delivery"], cfg, grid, result["family"][record["candidate"]]
        )
        assert record["cost"] == pytest.approx(whole["cost"], abs=1e-12)


def test_indivisible_rollout_overrun_is_recorded_and_rejected(cfg, zero_cost_clock, monkeypatch):
    original = pilot.continuation

    def slow_rollout(*args, **kwargs):
        result = original(*args, **kwargs)
        zero_cost_clock[0] += cfg.work_budget_s + 0.01
        return result

    monkeypatch.setattr(pilot, "continuation", slow_rollout)
    result = pilot.search(pilot.initial_state(cfg), cfg, pilot.query_grid(cfg.mapping), "cheap")
    assert result["work_s"] > cfg.work_budget_s
    assert not result["complete"]
    assert len(result["records"]) == 1
    assert not result["records"][0]["within_budget"]
    state = result["validation"].clone()
    assert not pilot.admission(result, state, pilot.motion_step(state, cfg, nominal=False), cfg)[0]


def test_long_worker_overrun_blocks_next_request_while_mission_continues(
    cfg, zero_cost_clock, monkeypatch
):
    original = pilot.search

    def long_worker(*args, **kwargs):
        result = original(*args, **kwargs)
        result["work_s"] = cfg.request_period_s + cfg.mapping.dt
        return result

    monkeypatch.setattr(pilot, "search", long_worker)
    episode = pilot.run_episode(cfg, "adaptive")
    assert len(episode["events"]) == 1
    event = episode["events"][0]
    assert not event["activated"]
    assert event["reason"] == "over_budget"
    assert event["worker_finished_time_s"] > cfg.request_period_s
    assert episode["terminal_tick"] == cfg.end
    assert len(episode["receipts"]) == cfg.end // cfg.sample + 1
    for record in episode["trace"]:
        np.testing.assert_array_equal(record["target"], pilot.initial_state(cfg).target[0])


@pytest.mark.parametrize("override", [{"release_delay_s": 2.0}, {"work_budget_s": 1.1}])
def test_unsupported_release_or_unreserved_admission_is_rejected(cfg, override):
    with pytest.raises(ValueError):
        replace(cfg, **override)
