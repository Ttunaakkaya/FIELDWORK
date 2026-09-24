"""Accept asynchronous route decisions without extending a mission's resources.

The adapter owns the real mission clock, monotonic clock and background worker.
This module owns only request identity, freshness, and atomic route activation;
it never advances a clock or accepts planner-reported progress. Call it serially
from the mission owner, not concurrently from planner callbacks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Literal

BenchmarkPaths = tuple[tuple[tuple[float, float], tuple[float, float]], ...]
DeliveryOutcome = Literal[
    "activated", "retained", "target_predicted_met", "expired", "over_budget", "stale_request"
]


@dataclass(frozen=True, slots=True)
class BenchmarkPlanRequest:
    request_id: int
    requested_tick: int
    deadline_tick: int
    expires_tick: int
    started_at: float
    route_version: int


@dataclass(frozen=True, slots=True)
class BenchmarkPlanDelivery:
    request_id: int
    outcome: DeliveryOutcome
    delivered_tick: int
    elapsed_seconds: float | None
    route_version: int


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and nonnegative")
    number = float(value)
    if not isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _paths(value: object) -> BenchmarkPaths:
    if not isinstance(value, Sequence) or not value:
        raise ValueError("paths must contain at least one directed line")
    result = []
    for line in value:
        if not isinstance(line, Sequence) or len(line) != 2:
            raise ValueError("each path must contain two finite two-dimensional points")
        points = []
        for point in line:
            if not isinstance(point, Sequence) or len(point) != 2:
                raise ValueError("each path must contain two finite two-dimensional points")
            if any(
                isinstance(x, bool) or not isinstance(x, Real) or not isfinite(float(x))
                for x in point
            ):
                raise ValueError("path coordinates must be finite real numbers")
            points.append((float(point[0]), float(point[1])))
        if points[0] == points[1]:
            raise ValueError("path endpoints must define a direction")
        result.append((points[0], points[1]))
    return tuple(result)


class BenchmarkPlanInbox:
    """Keep old routes until a matching, timely decision is delivered once.

    Requests expire at the next absolute sensing epoch or original deadline,
    whichever comes first. Wall-clock elapsed time independently enforces that
    same freshness horizon and the configured planning budget. Thus a stalled
    adapter cannot make an old snapshot fresh by reporting an unchanged tick.
    Elapsed time includes worker computation, transport and any injected delay;
    the decision's own elapsed-time field is deliberately ignored.

    ``begin`` supersedes any outstanding request. Every matching delivery consumes
    it, except malformed input, which raises without changing state. Late results
    cannot replace routes, and a route version increases only upon activation.
    The clock owner must stop execution at the original deadline; this module
    cannot stop a ROS timer or establish the freshness of an unstamped command.
    """

    def __init__(
        self,
        *,
        deadline_tick: int,
        sensing_ticks: int,
        dt: float,
        budget_seconds: float,
        initial_paths: Sequence[Sequence[Sequence[float]]],
        activation_policy: Literal["warning", "adaptive"] = "warning",
    ) -> None:
        self._deadline = _integer(deadline_tick, "deadline_tick", 1)
        self._period = _integer(sensing_ticks, "sensing_ticks", 1)
        self._dt = _nonnegative(dt, "dt")
        if self._dt == 0 or not isfinite(self._dt * self._deadline):
            raise ValueError("dt must define a positive finite mission duration")
        self._budget = _nonnegative(budget_seconds, "budget_seconds")
        self._paths = _paths(initial_paths)
        if activation_policy not in ("warning", "adaptive"):
            raise ValueError("activation_policy must be warning or adaptive")
        self._activation_policy = activation_policy
        self._version = 0
        self._generation = 0
        self._pending: BenchmarkPlanRequest | None = None
        self._last_tick = 0
        self._last_now = 0.0

    @property
    def current_paths(self) -> BenchmarkPaths:
        return self._paths

    @property
    def route_version(self) -> int:
        return self._version

    @property
    def pending_request(self) -> BenchmarkPlanRequest | None:
        return self._pending

    def _clock(self, tick: int, now: float) -> tuple[int, float]:
        tick = _integer(tick, "tick")
        now = _nonnegative(now, "now")
        if tick < self._last_tick or now < self._last_now:
            raise ValueError("mission and monotonic clocks cannot move backward")
        return tick, now

    def begin(self, *, tick: int, now: float) -> BenchmarkPlanRequest:
        """Capture request metadata from the owner's current observed clocks."""
        tick, now = self._clock(tick, now)
        if tick >= self._deadline:
            raise ValueError("cannot start planning at or after the original deadline")
        expires = min((tick // self._period + 1) * self._period, self._deadline)
        self._generation += 1
        self._pending = BenchmarkPlanRequest(
            self._generation, tick, self._deadline, expires, now, self._version
        )
        self._last_tick, self._last_now = tick, now
        return self._pending

    def deliver(
        self,
        request_id: int,
        plan: Mapping[str, Any],
        *,
        current_tick: int,
        now: float,
    ) -> BenchmarkPlanDelivery:
        """Consume a serialized native decision, preserving route anchors.

        The default policy activates only warned, one-robot recovery changes.
        The adaptive policy permits jointly changed routes with positive scored
        improvement, without a mission target or warning. Neither policy adds
        a guarantee after delay; no reanchoring or forecasting occurs here.
        """
        request_id = _integer(request_id, "request_id", 1)
        tick, now = self._clock(current_tick, now)
        request = self._pending
        elapsed: float | None = None
        outcome: DeliveryOutcome
        paths = self._paths
        if request is None or request_id != request.request_id:
            outcome = "stale_request"
        else:
            elapsed = now - request.started_at
            horizon = (request.expires_tick - request.requested_tick) * self._dt
            if tick >= request.expires_tick or elapsed >= horizon:
                outcome = "expired"
            elif elapsed > self._budget:
                outcome = "over_budget"
            else:
                paths, outcome = self._decision(plan)
        # Validation above completes before mutating any owned state.
        self._last_tick, self._last_now = tick, now
        if outcome != "stale_request":
            self._pending = None
        if outcome == "activated":
            self._paths = paths
            self._version += 1
        return BenchmarkPlanDelivery(request_id, outcome, tick, elapsed, self._version)

    def _decision(self, plan: Mapping[str, Any]) -> tuple[BenchmarkPaths, DeliveryOutcome]:
        if self._activation_policy == "adaptive":
            return self._adaptive_decision(plan)
        if not isinstance(plan, Mapping) or type(plan.get("warning")) is not bool:
            raise ValueError("plan must contain a boolean warning")
        paths = _paths(plan.get("chosen_paths"))
        if len(paths) != len(self._paths):
            raise ValueError("plan cannot change the original robot team")
        if "changed_robot" not in plan:
            raise ValueError("plan must identify changed_robot or explicitly retain routes")
        changed_robot = plan["changed_robot"]
        differences = [i for i, line in enumerate(paths) if line != self._paths[i]]
        if changed_robot is None:
            if differences:
                raise ValueError("retained decision must preserve all routes")
        else:
            robot = _integer(changed_robot, "changed_robot")
            if differences != [robot]:
                raise ValueError("decision must change exactly its identified robot's route")
        if not plan["warning"]:
            return paths, "target_predicted_met"
        return paths, "retained" if changed_robot is None else "activated"

    def _adaptive_decision(self, plan: Mapping[str, Any]) -> tuple[BenchmarkPaths, DeliveryOutcome]:
        if not isinstance(plan, Mapping):
            raise ValueError("plan must be a mapping")
        paths = _paths(plan.get("chosen_paths"))
        if len(paths) != len(self._paths):
            raise ValueError("plan cannot change the original robot team")
        changed = plan.get("changed_robots")
        if not isinstance(changed, Sequence):
            raise ValueError("adaptive plan must identify changed_robots")
        identified = tuple(_integer(robot, "changed_robots") for robot in changed)
        differences = tuple(i for i, line in enumerate(paths) if line != self._paths[i])
        if identified != differences:
            raise ValueError("changed_robots must identify exactly the changed routes")
        improvement = _nonnegative(plan.get("improvement"), "improvement")
        if differences and improvement == 0:
            raise ValueError("adaptive route changes require positive improvement")
        if not differences and improvement != 0:
            raise ValueError("retained routes must report zero improvement")
        return paths, "activated" if differences else "retained"
