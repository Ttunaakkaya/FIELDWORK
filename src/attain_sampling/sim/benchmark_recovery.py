"""Native benchmark development missions with charged planning and fixed resources.

This serial simulator uses the pinned LOS/controller/Euler model. Computation is
measured synchronously, then its elapsed time is consumed on the mission clock
while the old route continues. It is not an asynchronous ROS executor. Plans can
activate only at native control ticks, rounded up, and expire at the next sensing
epoch. Forecasts describe immediate, all-received fixed-route continuations;
their margins are conditional predictions, not post-delay guarantees.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from math import ceil, isfinite, sqrt
from time import perf_counter
from typing import Any, Literal

import numpy as np

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings
from attain_sampling.control.benchmark_routes import native_route_step
from attain_sampling.gp.protocol import FloatArray
from attain_sampling.integrations.benchmark import EpochMeasurementBridge, MeasurementReceipt
from attain_sampling.planning.benchmark_adaptive import plan_benchmark_adaptive
from attain_sampling.planning.benchmark_recovery import plan_benchmark_recovery

BenchmarkMethod = Literal[
    "fixed_route", "monitor_only", "native_recovery", "native_adaptive", "native_always"
]


@dataclass(frozen=True, slots=True)
class BenchmarkMissionSettings:
    method: BenchmarkMethod = "native_recovery"
    gate: BenchmarkGateSettings = field(
        default_factory=lambda: BenchmarkGateSettings((0.0, 20.0, 0.0, 14.0), 1.0)
    )
    deadline_ticks: int = 200
    sensing_ticks: int = 20
    target: float = 0.1779786077640211
    length_scale: float = 3.0
    signal_variance: float = 1.0
    noise_variance: float = 0.0225
    minimum_improvement: float = 1e-6
    planning_budget_s: float = 1.9
    added_latency_s: float = 0.0
    seed: int = 7
    adaptive_lookahead_epochs: int = 1
    fixed_delay_s: float | None = None

    def __post_init__(self) -> None:
        if self.method not in (
            "fixed_route",
            "monitor_only",
            "native_recovery",
            "native_adaptive",
            "native_always",
        ):
            raise ValueError("Unknown native benchmark method")
        for name in ("deadline_ticks", "sensing_ticks"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("target", "minimum_improvement", "planning_budget_s", "added_latency_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (
            type(self.adaptive_lookahead_epochs) is not int
            or not 1 <= self.adaptive_lookahead_epochs <= 3
        ):
            raise ValueError("adaptive_lookahead_epochs must be an integer from 1 to 3")
        if self.fixed_delay_s is not None and (
            isinstance(self.fixed_delay_s, bool)
            or not isfinite(self.fixed_delay_s)
            or self.fixed_delay_s < 0
        ):
            raise ValueError("fixed_delay_s must be finite and nonnegative or None")
        step_ns = round(self.gate.dt * 1e9)
        if step_ns <= 0 or abs(step_ns / 1e9 - self.gate.dt) > 1e-12:
            raise ValueError("Native step must be representable in integer nanoseconds")


@dataclass(frozen=True, slots=True)
class BenchmarkMissionState:
    tick: int
    time_s: float
    positions: tuple[tuple[float, float], ...]
    headings: tuple[float, ...]
    observation_count: int
    mean_variance: float
    max_variance: float
    target_met: bool


class BenchmarkRecoveryMission:
    """Own native motion, sensor receipts, route activation and the original clock.

    ``field_values`` is used only by the sensor and final map-error evaluation;
    the planner sees an isolated received GP. Motion holds and measurement losses
    are externally scheduled development disturbances and are not forecast inputs.
    Construction samples tick zero. ``advance`` closes one complete control tick;
    ``finish`` returns a detached JSON-compatible record and is repeatable.
    """

    def __init__(
        self,
        settings: BenchmarkMissionSettings,
        *,
        positions: FloatArray,
        headings: FloatArray,
        paths: FloatArray,
        query: FloatArray,
        field_values: Callable[[FloatArray], FloatArray],
        motion_holds: frozenset[int] = frozenset(),
        measurement_losses: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        self.settings = settings
        self._positions = np.array(positions, dtype=float, copy=True)
        self._headings = np.array(headings, dtype=float, copy=True)
        self._paths = np.array(paths, dtype=float, copy=True)
        self._query = np.array(query, dtype=float, copy=True)
        # Validate initial geometry and route contract without advancing motion.
        native_route_step(self._positions, self._headings, self._paths, settings.gate, hold=True)
        robots = len(self._positions)
        if any(type(t) is not int or not 1 <= t <= settings.deadline_ticks for t in motion_holds):
            raise ValueError("Motion holds must name transitions in the original mission")
        if any(
            type(t) is not int
            or type(r) is not int
            or not 0 <= r < robots
            or not 0 <= t <= settings.deadline_ticks
            or t % settings.sensing_ticks
            for t, r in measurement_losses
        ):
            raise ValueError("Measurement losses must name configured robot sensing epochs")
        self._field = field_values
        self._holds = frozenset(motion_holds)
        self._losses = frozenset(measurement_losses)
        self._step_ns = round(settings.gate.dt * 1e9)
        self._bridge = EpochMeasurementBridge(
            robots=robots,
            sensing_period_ns=settings.sensing_ticks * self._step_ns,
            deadline_ns=settings.deadline_ticks * self._step_ns,
            query=self._query,
            length_scale=settings.length_scale,
            signal_variance=settings.signal_variance,
            noise_variance=settings.noise_variance,
        )
        # Index by absolute epoch/robot so method differences never shift noise.
        epochs = settings.deadline_ticks // settings.sensing_ticks + 1
        self._noise = np.random.default_rng(settings.seed).normal(
            0.0, sqrt(settings.noise_variance), (epochs, robots)
        )
        self._tick = 0
        self._initial_positions = self._positions.copy()
        self._initial_headings = self._headings.copy()
        self._initial_paths = self._paths.copy()
        self._pending: dict[str, Any] | None = None
        self._decisions: list[dict[str, Any]] = []
        self._motion: list[dict[str, Any]] = []
        self._beliefs: list[dict[str, Any]] = []
        self._sample_and_record()
        self._start_decision()
        self._deliver()

    def read(self) -> BenchmarkMissionState:
        belief = self._bridge.read()
        return BenchmarkMissionState(
            self._tick,
            self._tick * self.settings.gate.dt,
            tuple((float(x), float(y)) for x, y in self._positions),
            tuple(float(a) for a in self._headings),
            belief.observation_count,
            belief.mean_latent_variance,
            belief.max_latent_variance,
            belief.mean_latent_variance <= self.settings.target,
        )

    def _sample_and_record(self) -> None:
        if self._tick % self.settings.sensing_ticks:
            return
        values = np.asarray(self._field(self._positions.copy()), dtype=float)
        if values.shape != (len(self._positions),) or not np.all(np.isfinite(values)):
            raise ValueError("Sensor field must return one finite scalar per position")
        for robot, xy in enumerate(self._positions):
            if (self._tick, robot) in self._losses:
                continue
            value = values[robot] + self._noise[self._tick // self.settings.sensing_ticks, robot]
            self._bridge.ingest(
                MeasurementReceipt(
                    robot,
                    self._tick * self._step_ns,
                    self._tick * self._step_ns,
                    (float(xy[0]), float(xy[1])),
                    float(value),
                )
            )
        self._beliefs.append(asdict(self.read()))

    def _start_decision(self) -> None:
        s = self.settings
        if (
            s.method == "fixed_route"
            or self._pending is not None
            or self._tick >= s.deadline_ticks
            or self._tick % s.sensing_ticks
        ):
            return
        started = perf_counter()
        belief = self._bridge.copy_belief()
        if s.method == "native_adaptive":
            plan = asdict(
                plan_benchmark_adaptive(
                    belief,
                    self._query,
                    self._positions,
                    self._headings,
                    self._paths,
                    current_tick=self._tick,
                    deadline_tick=s.deadline_ticks,
                    sensing_ticks=s.sensing_ticks,
                    settings=s.gate,
                    minimum_improvement=s.minimum_improvement,
                    lookahead_epochs=s.adaptive_lookahead_epochs,
                )
            )
            forecast_scope = f"joint native lines over {s.adaptive_lookahead_epochs} sensing epochs"
        else:
            plan = asdict(
                plan_benchmark_recovery(
                    belief,
                    self._query,
                    self._positions,
                    self._headings,
                    self._paths,
                    current_tick=self._tick,
                    deadline_tick=s.deadline_ticks,
                    sensing_ticks=s.sensing_ticks,
                    target=s.target,
                    settings=s.gate,
                    minimum_improvement=s.minimum_improvement,
                )
            )
            forecast_scope = "immediate fixed-route all-received continuation"
        compute_s = perf_counter() - started
        elapsed_s = (compute_s if s.fixed_delay_s is None else s.fixed_delay_s) + s.added_latency_s
        due_tick = self._tick + ceil(elapsed_s / s.gate.dt)
        expiry_tick = min(self._tick + s.sensing_ticks, s.deadline_ticks)
        event: dict[str, Any] = {
            "requested_tick": self._tick,
            "available_time_s": self._tick * s.gate.dt + elapsed_s,
            "activation_tick": due_tick,
            "expires_tick": expiry_tick,
            "compute_s": compute_s,
            "decision_delay_s": elapsed_s,
            "added_latency_s": s.added_latency_s,
            "charged_delay_s": (due_tick - self._tick) * s.gate.dt,
            "outcome": "pending",
            "delivered_tick": None,
            "forecast_scope": forecast_scope,
            "plan": plan,
        }
        self._decisions.append(event)
        self._pending = event

    def _deliver(self) -> None:
        event = self._pending
        if event is None or event["activation_tick"] > self._tick:
            return
        event["delivered_tick"] = self._tick
        elapsed_s = event["decision_delay_s"]
        if self._tick >= event["expires_tick"]:
            event["outcome"] = "expired"
        elif elapsed_s > self.settings.planning_budget_s:
            event["outcome"] = "over_budget"
        elif self.settings.method == "monitor_only":
            event["outcome"] = "monitor_only"
        elif (
            self.settings.method not in ("native_adaptive", "native_always")
            and not event["plan"]["warning"]
        ):
            event["outcome"] = "target_predicted_met"
        elif (
            not event["plan"]["changed_robots"]
            if self.settings.method == "native_adaptive"
            else event["plan"]["changed_robot"] is None
        ):
            event["outcome"] = "retained"
        else:
            # Keep snapshot line coordinates. Reanchoring would silently execute
            # a different route from the one whose score was recorded.
            self._paths = np.array(event["plan"]["chosen_paths"], dtype=float)
            event["outcome"] = "activated"
        self._pending = None

    def advance(self) -> BenchmarkMissionState:
        if self._tick >= self.settings.deadline_ticks:
            return self.read()
        tick = self._tick + 1
        result = native_route_step(
            self._positions,
            self._headings,
            self._paths,
            self.settings.gate,
            hold=tick in self._holds,
        )
        self._positions = np.asarray(result.predicted_positions, dtype=float)
        self._headings = np.asarray(result.predicted_headings, dtype=float)
        self._tick = tick
        self._motion.append({"tick": tick, "paths": self._paths.tolist(), **asdict(result)})
        self._sample_and_record()
        self._deliver()
        self._start_decision()
        self._deliver()
        if self._tick == self.settings.deadline_ticks and self._pending is not None:
            self._pending["outcome"] = "deadline_expired"
            self._pending = None
        return self.read()

    def finish(self) -> dict[str, Any]:
        while self._tick < self.settings.deadline_ticks:
            self.advance()
        truth = np.asarray(self._field(self._query.copy()), dtype=float)
        belief = self._bridge.read()
        if truth.shape != self._query.shape[:1] or not np.all(np.isfinite(truth)):
            raise ValueError("Evaluation field must return one finite scalar per query")
        result = {
            "schema_version": 1,
            "scope": "native_model_development_simulation_with_charged_planning",
            "status": "completed",
            "settings": asdict(self.settings),
            "initial_positions": self._initial_positions.tolist(),
            "initial_headings": self._initial_headings.tolist(),
            "initial_paths": self._initial_paths.tolist(),
            "query": self._query.tolist(),
            "motion_holds": sorted(self._holds),
            "measurement_losses": sorted(self._losses),
            "motion": self._motion,
            "beliefs": self._beliefs,
            "receipts": [asdict(r) for r in belief.receipts],
            "decisions": self._decisions,
            "summary": {
                **asdict(self.read()),
                "map_rmse": float(np.sqrt(np.mean((np.asarray(belief.mean) - truth) ** 2))),
                "activated_plans": sum(d["outcome"] == "activated" for d in self._decisions),
                "rejected_plans": sum(
                    d["outcome"] in ("expired", "over_budget", "deadline_expired")
                    for d in self._decisions
                ),
                "planning_compute_s": sum(d["compute_s"] for d in self._decisions),
                "gate_holds": sum(m["reason"] != "accepted" for m in self._motion),
            },
            "limits": (
                "Conditional native forecasts, tick-rounded planning delay; "
                "no ROS scheduling, held-out benefit or physical safety claim."
            ),
        }
        return deepcopy(result)

    def failure_record(self, failure: str) -> dict[str, Any]:
        """Detach the real accepted prefix without advancing or fabricating completion."""
        belief = self._bridge.read()
        return deepcopy(
            {
                "schema_version": 1,
                "status": "failed",
                "failure": failure,
                "settings": asdict(self.settings),
                "initial_positions": self._initial_positions.tolist(),
                "initial_headings": self._initial_headings.tolist(),
                "initial_paths": self._initial_paths.tolist(),
                "query": self._query.tolist(),
                "motion_holds": sorted(self._holds),
                "measurement_losses": sorted(self._losses),
                "motion": self._motion,
                "beliefs": self._beliefs,
                "receipts": [asdict(r) for r in belief.receipts],
                "decisions": self._decisions,
                "summary": {**asdict(self.read()), "target_met": False},
            }
        )
