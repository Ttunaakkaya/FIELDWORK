"""Bounded recovery profile with decisions delivered on the original mission clock.

Call read(), advance() for one original physical tick, or finish(). Results carry
warnings, decisions and actual activation events. Nominal forecasts are heuristic
conditional scores, not physical feasibility or impossibility certificates. This
profile currently supports two holonomic robots with ExactGP and the displacement
filter over a 20-second mission, 0.5-second motion ticks and 2-second sensing.

The common acceptance cap discards completed over-budget results; it does not
preempt computation. Old commands continue until actual decision availability.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from time import perf_counter
from typing import Any, Literal

import numpy as np

from attain_sampling.gp.protocol import FloatArray
from attain_sampling.sim import mapping
from attain_sampling.sim._recovery_forecast import evaluate
from attain_sampling.sim._recovery_loss import evaluate_loss
from attain_sampling.sim._recovery_monitor import monitor, observation, snapshot, value_of
from attain_sampling.sim.mapping_config import MappingConfig

__all__ = ["RecoveryMission", "RecoverySettings"]


@dataclass(frozen=True, slots=True)
class RecoverySettings:
    """Execution settings; a fixed delay overrides measured time for diagnostics.

    monitor_only computes the nominal warning and retains ordinary B2 actions.
    progress_warning is an experimental history correction, not the primary method.
    loss_joint and loss_receipt are experimental one-interval action selectors
    invoked only after an observed loss, not deadline-warning predictors.
    """

    method: Literal[
        "B2",
        "geometry_rollout",
        "nominal_warning",
        "progress_warning",
        "monitor_only",
        "loss_joint",
        "loss_receipt",
    ] = "nominal_warning"
    fixed_delay_s: float | None = None
    acceptance_budget_s: float | None = 0.5
    initial_positions: tuple[tuple[float, float], ...] | None = None
    disturbance_ticks: tuple[int, int] | None = None


def _validate(config: MappingConfig, settings: RecoverySettings) -> None:
    if (
        (config.model, config.controller, config.gp_backend, config.robot_count)
        != ("holonomic", "filter", "exact", 2)
        or (config.duration_s, config.dt, config.sample_period_s) != (20.0, 0.5, 2.0)
        or config.target_mean_variance is None
    ):
        raise ValueError(
            "Recovery requires two holonomic/filter ExactGP robots, "
            "a fixed target, and a 20s/0.5s/2s clock"
        )
    if settings.method not in (
        "B2",
        "geometry_rollout",
        "nominal_warning",
        "progress_warning",
        "monitor_only",
        "loss_joint",
        "loss_receipt",
    ):
        raise ValueError("Recovery method is unsupported")
    for value in (settings.fixed_delay_s, settings.acceptance_budget_s):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(
                "Recovery delays and acceptance budgets must be finite and nonnegative"
            )
    if settings.initial_positions is not None:
        positions = np.asarray(settings.initial_positions, dtype=float)
        if (
            positions.shape != (2, 2)
            or not np.all(np.isfinite(positions))
            or np.any(positions < 0)
            or np.any(positions > config.domain)
        ):
            raise ValueError(
                "Recovery initial positions must be finite two-robot coordinates inside the domain"
            )
        if mapping.segment_min_separation(positions, positions) < config.min_separation:
            raise ValueError("Recovery initial positions violate separation")
    if settings.disturbance_ticks is not None:
        pulse = settings.disturbance_ticks
        if (
            len(pulse) != 2
            or any(type(tick) is not int for tick in pulse)
            or not 1 <= pulse[0] <= pulse[1] <= 40
        ):
            raise ValueError(
                "Recovery disturbance ticks must be an ordered integer interval inside 1..40"
            )


class RecoveryMission(mapping._MissionExecution):
    """The complete-tick mission interface with bounded conditional recovery."""

    def __init__(self, config: MappingConfig, settings: RecoverySettings | None = None) -> None:
        settings = settings if settings is not None else RecoverySettings()
        _validate(config, settings)
        self.settings = settings
        self.physical_time_s = 0.0
        self.schedule = {
            "fixed_delay_s": settings.fixed_delay_s,
            "acceptance_budget_s": settings.acceptance_budget_s,
        }
        self.pending: dict[str, Any] | None = None
        self.active_command: Any = None
        self.events: list[dict[str, Any]] = []
        self.administration_s = 0.0
        self.case: dict[str, Any] = {}
        if settings.initial_positions is not None:
            self.case["starts"] = settings.initial_positions
        if settings.disturbance_ticks is not None:
            self.case["pulse_ticks"] = settings.disturbance_ticks
        self.arm = settings.method
        self.observations: list[dict[str, Any]] = []
        self.decision_records: list[dict[str, Any]] = []
        super().__init__(config, "adaptive")

    def read(self) -> mapping._MissionView:
        """Observe a closed tick, or the exact accepted prefix of a failed tick."""
        view = super().read()
        if self.status == "failed" and self._result is not None:
            return replace(view, time_s=self._result["summary"]["completion_time_s"])
        return view

    def _prepare_open_loop(self) -> None:
        if "starts" in self.case:
            self.positions = np.asarray(self.case["starts"], dtype=float)
            self.starts = self.positions.copy()
            self.static_paths[0] = self.positions.copy()
        super()._prepare_open_loop()

    def _ordinary_move(self) -> None:
        original = self.config
        pulse = self.case.get("pulse_ticks")
        if pulse is not None and (not pulse[0] <= self.reached_tick + 1 <= pulse[1]):
            self.config = replace(original, drift_strength=0.0)
        try:
            super()._move()
        finally:
            self.config = original

    def _install(self, action: FloatArray, path: list[FloatArray] | None = None) -> None:
        """Replace future diagnostic reference and goals; never replay past motion."""
        # Reference path is diagnostic only; actual feedback continues from the live pose.
        offset = self.reached_tick - self.tick
        remaining = self.end_tick - self.reached_tick
        if path is None:
            path = [
                self.positions + i / remaining * (action - self.positions)
                for i in range(remaining + 1)
            ]
        self.segment_path = self.segment_path[:offset] + list(path)
        self.segment_goals = self.segment_goals[:offset] + [action.copy() for _ in range(remaining)]
        self.active_command = action.copy()
        self.previous_targets = action.copy()

    def _clock(self, request: dict[str, Any]) -> None:
        if "ready_time_s" not in request:
            delay = self.schedule["fixed_delay_s"]
            if delay is None:
                delay = request["decision_s"]
            request["ready_time_s"] = request["request_tick"] * self.config.dt + delay
            request["ready_tick"] = request["ready_time_s"] / self.config.dt
            request["charged_delay_s"] = delay
            request["activation_time_s"] = None

    def _event(self, kind: str, request: dict[str, Any], **extra: Any) -> None:
        self._clock(request)
        self.events.append(
            {
                "kind": kind,
                "tick": self.reached_tick,
                "time_s": self.physical_time_s,
                "request_tick": request["request_tick"],
                "ready_tick": request["ready_tick"],
                "ready_time_s": request["ready_time_s"],
                "expiry_tick": request["expiry_tick"],
                **extra,
            }
        )

    def _deliver(self) -> None:
        started = perf_counter()
        request = self.pending
        if request is not None:
            self._clock(request)
            now = self.physical_time_s
            if now >= request["expiry_tick"] * self.config.dt:
                request["status"] = "expired"
                self._event("expired", request)
                self.pending = None
            elif now >= request["ready_time_s"]:
                if request["budget_exceeded"]:
                    request["status"] = "budget_rejected"
                elif not request["structurally_valid"]:
                    request["status"] = "invalid_rejected"
                else:
                    action = np.asarray(request["selected_action"])
                    path = (
                        [np.asarray(point) for point in request["selected_preview"]]
                        if now == request["request_tick"] * self.config.dt
                        else None
                    )
                    # An unchanged goal must not refresh physical feedback mid-tick.
                    if not np.array_equal(action, self.active_command):
                        self._install(action, path)
                    self.expected_variance[self.end_tick] = request["request_next_mean"]
                    request["status"] = "activated"
                    request["activation_tick"] = now / self.config.dt
                    request["activation_time_s"] = now
                self._event(request["status"], request, action=self.active_command.tolist())
                self.pending = None
        self.administration_s += perf_counter() - started

    def _move(self) -> None:
        self.physical_time_s = self.reached_tick * self.config.dt
        request = self.pending
        end_time = (self.reached_tick + 1) * self.config.dt
        split = (
            request is not None
            and self.physical_time_s < request["ready_time_s"] < end_time
            and (request["ready_time_s"] < request["expiry_tick"] * self.config.dt)
            and (not request["budget_exceeded"])
            and request["structurally_valid"]
            and (not np.array_equal(request["selected_action"], self.active_command))
        )
        if not split:
            if request is not None and self.physical_time_s < request["ready_time_s"] < end_time:
                self.physical_time_s = request["ready_time_s"]
                self._deliver()
            self._ordinary_move()
            self.physical_time_s = end_time
            self._deliver()
            return
        assert request is not None
        self._split_move(request, end_time)

    def _split_move(self, request: dict[str, Any], end_time: float) -> None:
        start_time = self.physical_time_s
        arrival = request["ready_time_s"]
        prefix_s, remaining_s = (arrival - start_time, end_time - arrival)
        offset = self.reached_tick - self.tick
        original_positions, original_headings = (self.positions.copy(), self.headings.copy())
        old_goal = self.active_command.copy()
        self.next_tick = self.reached_tick + 1
        config = self.config
        pulse = self.case.get("pulse_ticks")
        if pulse is not None and (not pulse[0] <= self.next_tick <= pulse[1]):
            config = replace(config, drift_strength=0.0)
        full_end, mid_heading, old_intervention, _, old_turn = mapping._advance(
            original_positions,
            original_headings,
            old_goal,
            config,
            self.next_tick,
            disturbed=True,
            control_events=self.controls,
            phase="execution",
        )
        # Follow the already-filtered old velocity until the decision actually arrives.
        # Reuse this physical tick's innovation for the remaining segment.
        mid = original_positions + prefix_s / config.dt * (full_end - original_positions)
        separation1 = mapping.segment_min_separation(original_positions, mid)
        event = self.controls[-1]
        event.update(
            time_s=arrival,
            start_time_s=start_time,
            duration_s=prefix_s,
            filter_horizon_s=config.dt,
            original_filtered_endpoint=full_end.tolist(),
            segment_min_separation=separation1,
        )
        self.positions, self.headings = (mid, mid_heading)
        self.physical_time_s = arrival
        self._deliver()
        new_goal = self.active_command.copy()
        lengths1 = np.linalg.norm(mid - original_positions, axis=1)
        try:
            finish, final_heading, new_intervention, separation2, new_turn = mapping._advance(
                mid,
                mid_heading,
                new_goal,
                config,
                self.next_tick,
                disturbed=True,
                control_events=self.controls,
                phase="execution",
                duration_s=remaining_s,
            )
        except mapping.ControlFailure:
            # The old command's prefix already happened; retain it even though
            # the remaining transition was rejected and the tick never closed.
            self.distance_travelled += lengths1
            self.max_speed_observed = max(
                self.max_speed_observed, float(np.max(lengths1 / prefix_s))
            )
            self.max_turn_observed = max(self.max_turn_observed, float(np.max(np.abs(old_turn))))
            self.minimum_separation = min(self.minimum_separation, separation1)
            self.interventions += int(old_intervention)
            self.motion.append(
                {
                    "time_s": arrival,
                    "planned_positions": mid.tolist(),
                    "positions": mid.tolist(),
                    "targets": new_goal.tolist(),
                    "headings": mid_heading.tolist(),
                    "speeds": (lengths1 / prefix_s).tolist(),
                    "turn_rates": old_turn.tolist(),
                    "safety_intervention": old_intervention,
                    "segment_min_separation": separation1,
                    "control_event_index": len(self.controls) - 2,
                    "plan_id": None,
                    "pieces": [
                        {
                            "start_time_s": start_time,
                            "end_time_s": arrival,
                            "physical_tick": self.next_tick,
                            "positions_before": original_positions.tolist(),
                            "positions_after": mid.tolist(),
                            "headings_before": original_headings.tolist(),
                            "headings_after": mid_heading.tolist(),
                            "targets": old_goal.tolist(),
                        }
                    ],
                }
            )
            raise
        lengths2 = np.linalg.norm(finish - mid, axis=1)
        speeds = np.maximum(lengths1 / prefix_s, lengths2 / remaining_s)
        self.distance_travelled += lengths1 + lengths2
        self.max_speed_observed = max(self.max_speed_observed, float(np.max(speeds)))
        self.max_turn_observed = max(
            self.max_turn_observed, float(np.max(np.abs(old_turn))), float(np.max(np.abs(new_turn)))
        )
        separation = min(separation1, separation2)
        self.minimum_separation = min(self.minimum_separation, separation)
        intervention = old_intervention or new_intervention
        self.interventions += int(intervention)
        self.positions, self.headings = (finish, final_heading)
        self.reached_tick = self.next_tick
        self.physical_time_s = end_time
        pieces = []
        for t0, t1, before, after, h0, h1, goal in (
            (
                start_time,
                arrival,
                original_positions,
                mid,
                original_headings,
                mid_heading,
                old_goal,
            ),
            (arrival, end_time, mid, finish, mid_heading, final_heading, new_goal),
        ):
            pieces.append(
                {
                    "start_time_s": t0,
                    "end_time_s": t1,
                    "physical_tick": self.next_tick,
                    "positions_before": before.tolist(),
                    "positions_after": after.tolist(),
                    "headings_before": h0.tolist(),
                    "headings_after": h1.tolist(),
                    "targets": goal.tolist(),
                }
            )
        self.motion.append(
            {
                "time_s": end_time,
                "planned_positions": self.segment_path[offset + 1].tolist(),
                "positions": finish.tolist(),
                "targets": new_goal.tolist(),
                "headings": final_heading.tolist(),
                "speeds": speeds.tolist(),
                "turn_rates": (
                    mapping._wrap(final_heading - original_headings) / config.dt
                ).tolist(),
                "safety_intervention": intervention,
                "segment_min_separation": separation,
                "control_event_index": len(self.controls) - 1,
                "plan_id": None,
                "pieces": pieces,
            }
        )
        self._deliver()

    def _failed(self, failure: mapping.ControlFailure) -> dict[str, Any]:
        result = super()._failed(failure)
        # Endpoint chords lose turns within split ticks. The live accumulators
        # count only accepted physical pieces, including any terminal prefix.
        result["summary"].update(
            path_length=float(np.sum(self.distance_travelled)),
            path_length_per_robot=self.distance_travelled.tolist(),
            min_separation=self.minimum_separation,
            max_speed_observed=self.max_speed_observed,
            max_turn_rate_observed=self.max_turn_observed,
            safety_interventions=self.interventions,
            control_interventions=self.interventions,
        )
        result["frames"][-1].update(
            path_length=result["summary"]["path_length"], min_separation=self.minimum_separation
        )
        return result

    def _finalize(self, result: dict[str, Any]) -> None:
        result["decision_events"] = deepcopy(self.events)
        result["decision_details"] = deepcopy(self.decision_records)
        result["decisions"] = [
            {key: deepcopy(value) for key, value in row.items() if key != "table"}
            for row in self.decision_records
        ]
        result["recovery"] = {
            "settings": asdict(self.settings),
            "scope": (
                "independent fixed-resource recovery profile; "
                "not ECC reproduction or a calibrated probability"
            ),
        }
        super()._finalize(result)

    def _plan_interval(self, variance: FloatArray) -> None:
        self._deliver()
        self.segment_path, self.segment_goals = ([], [])
        if self.tick >= self.total_ticks:
            return
        self.end_tick = self.boundaries[self.epoch + 1]
        if self.active_command is None:
            self.active_command = self.positions.copy()
        self._install(self.active_command)
        self.expected_variance[self.end_tick] = float(np.mean(variance))
        method = self.arm
        started = perf_counter()
        self.planning_started = started
        state = deepcopy(snapshot(self))
        steps = self.end_tick - self.tick
        base = mapping._select_targets(
            state.gp, state.positions, state.headings, state.query, state.config, steps
        )
        path, _, _ = mapping._preview(
            state.positions,
            state.headings,
            base,
            state.config,
            state.tick,
            steps,
            control_events=self.controls,
        )
        chosen, table, index, warning = (base, None, 0, None)
        gate = method in ("nominal_warning", "progress_warning", "monitor_only")
        if gate:
            observed = observation(self, variance)
            history = self.observations if method == "progress_warning" else []
            warning = monitor(history + [observed], base)
        invoke = method == "geometry_rollout" or (
            method in ("nominal_warning", "progress_warning")
            and warning is not None
            and warning[method]
        )
        loss_method = method in ("loss_joint", "loss_receipt")
        if loss_method and self.received < self.attempted:
            invoke = True
            table = evaluate_loss(
                state,
                received=self.received,
                attempted=self.attempted,
                receipt_weighted=method == "loss_receipt",
                control_events=self.controls,
            )
            index = table["selected_index"]
            if index is not None:
                candidate = table["candidates"][index]
                chosen = np.asarray(candidate["action"])
                path = [np.asarray(pose) for pose in candidate["preview"]]
        elif invoke:
            table = evaluate(state, base_forecast=warning["forecast"] if warning else None)
            index = table["selected_index"]
            if index is not None:
                chosen = np.asarray(table["candidates"][index]["action"])
                if not np.array_equal(chosen, base):
                    path, _, _ = mapping._preview(
                        state.positions,
                        state.headings,
                        chosen,
                        state.config,
                        state.tick,
                        steps,
                        control_events=self.controls,
                    )
        next_mean = float(np.mean(state.gp.fantasy_variance(state.query, path[-1])))
        valid = bool(
            chosen.shape == (2, 2)
            and np.all(np.isfinite(chosen))
            and np.all(chosen >= 0)
            and np.all(chosen <= state.config.domain)
        )
        if method == "progress_warning":
            self.observations = (self.observations + [observed])[-2:]
        fixed = self.schedule["fixed_delay_s"]
        budget = self.schedule.get("acceptance_budget_s")
        request = {
            "request_tick": self.tick,
            "expiry_tick": self.end_tick,
            "ready_tick": None,
            "decision_s": None,
            "charged_delay_s": None,
            "budget_exceeded": False,
            "structurally_valid": valid,
            "status": "pending",
            "activation_tick": None,
            "positions": state.positions.tolist(),
            "headings": state.headings.tolist(),
            "request_observations": state.gp.observation_count,
            "selected_action": chosen.tolist(),
            "base_action": base.tolist(),
            "selected_index": index,
            "selected_preview": np.asarray(path).tolist(),
            "request_next_mean": next_mean,
            "base_forecast": None
            if loss_method
            else value_of(table["base_forecast"])
            if table
            else warning["nominal_terminal"]
            if warning
            else None,
            "selected_forecast": value_of(table["candidates"][index]["forecast"])
            if table and index is not None and not loss_method
            else None,
            "forecast_scope": (
                "request-time nominal next-interval receipt objective; "
                "not a deadline margin or target probability"
                if loss_method
                else "request-time immediate nominal B2; progress is a two-interval "
                "persistence heuristic, neither anticipates unknown future latency"
            ),
            "search_invoked": bool(invoke),
            "method": method,
            "warning": warning,
            "table": table,
        }
        # Include output preparation in the decision's measured cost. Event recording
        # and physical delivery bookkeeping are separate administration overhead.
        decision_s = perf_counter() - started
        self.planning_started = None
        self.planning_s += decision_s
        delay = decision_s if fixed is None else fixed
        request.update(
            decision_s=decision_s,
            charged_delay_s=delay,
            ready_tick=self.tick + delay / self.config.dt,
            budget_exceeded=budget is not None and decision_s > budget,
        )
        self.decision_records.append(request)
        self.pending = request
        self._event("requested", request, previous_action=self.active_command.tolist())
        self._deliver()
