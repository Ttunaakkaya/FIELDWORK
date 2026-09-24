"""Bounded charged-clock adapter for the historical one-USV controller.

Measured synchronous worker time is replayed on a discrete physical clock. This
is not concurrency or hard preemption. The last control interval is reserved for
admission: its disturbance is observed and its incumbent command committed at
interval start. There is no sensor event inside that interval. Admission may
inspect that committed command, never future innovations or latent field values.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from attain_sampling.gp.exact import ExactGP
from attain_sampling.gp.protocol import FloatArray
from attain_sampling.random import indexed_normal
from attain_sampling.sim.mapping import _select_targets
from attain_sampling.sim.mapping_config import MappingConfig, _usv_inset, initial_positions
from attain_sampling.sim.mapping_motion import _advance


@dataclass(frozen=True)
class PilotConfig:
    mapping: MappingConfig
    request_period_s: float = 10.0
    release_delay_s: float = 2.5
    work_budget_s: float = 2.0
    shock_probability: float = 0.15

    def __post_init__(self) -> None:
        c = self.mapping
        if c.robot_count != 1 or c.model != "usv_curvature" or c.gp_backend != "exact":
            raise ValueError("pilot requires one historical curvature USV and ExactGP")
        for v in (self.request_period_s, self.release_delay_s):
            if not math.isfinite(v) or v <= 0 or not math.isclose(v / c.dt, round(v / c.dt)):
                raise ValueError("request/release times must be positive tick multiples")
        if not 0 < self.work_budget_s <= self.release_delay_s - c.dt:
            raise ValueError("work budget must leave one complete admission interval")
        if self.release_delay_s >= self.request_period_s or not 0 <= self.shock_probability <= 1:
            raise ValueError("invalid request spacing or shock probability")
        # Sensor callbacks at an admission endpoint need a different scheduling
        # contract. Reject such a profile instead of peeking at a future receipt.
        total = round(c.duration_s / c.dt)
        for request in range(0, total, self.period):
            if (request + self.delay) % self.sample == 0:
                raise ValueError("release must not coincide with a sensing event")

    @property
    def period(self) -> int:
        return round(self.request_period_s / self.mapping.dt)

    @property
    def delay(self) -> int:
        return round(self.release_delay_s / self.mapping.dt)

    @property
    def sample(self) -> int:
        return round(self.mapping.sample_period_s / self.mapping.dt)

    @property
    def end(self) -> int:
        return round(self.mapping.duration_s / self.mapping.dt)


@dataclass
class PilotState:
    tick: int
    positions: FloatArray
    headings: FloatArray
    target: FloatArray
    gp: ExactGP
    receipts: list[dict[str, Any]] = field(default_factory=list)
    pending_ordinary: tuple[int, FloatArray] | None = None

    def clone(self) -> PilotState:
        return deepcopy(self)

    def fingerprint(self) -> str:
        # Measured values are intentionally excluded: this is a fixed-covariance
        # planner. Actual observations remain private to each error reconstruction.
        parts = [self.positions, self.headings, self.target, self.gp._x]
        if self.pending_ordinary is not None:
            parts.extend([np.asarray([self.pending_ordinary[0]]), self.pending_ordinary[1]])
        return hashlib.sha256(
            str(self.tick).encode() + b"".join(a.tobytes() for a in parts)
        ).hexdigest()


def query_grid(c: MappingConfig, shape: tuple[int, int] | None = None) -> FloatArray:
    nx, ny = c.grid_shape if shape is None else shape
    # Cell-centre quadrature supports an interpretable uniform-area refinement.
    xx, yy = np.meshgrid(
        (np.arange(nx) + 0.5) * c.domain[0] / nx, (np.arange(ny) + 0.5) * c.domain[1] / ny
    )
    return np.column_stack((xx.ravel(), yy.ravel()))


def initial_state(cfg: PilotConfig) -> PilotState:
    c = cfg.mapping
    p = initial_positions(c)
    gp = ExactGP(
        length_scale=c.length_scale,
        signal_variance=c.signal_variance,
        noise_variance=c.noise_std**2,
    )
    gp.update(p, np.zeros(1))
    return PilotState(
        0,
        p,
        np.zeros(1),
        np.array([[c.domain[0] - _usv_inset(c), p[0, 1]]]),
        gp,
        [{"tick": 0, "position": p[0].tolist(), "received": True}],
    )


def motion_step(
    state: PilotState, cfg: PilotConfig, *, nominal: bool
) -> tuple[FloatArray, FloatArray, bool]:
    c = cfg.mapping
    tick = state.tick + 1
    # Innovations are independently indexed by physical tick, not planner calls.
    shocked = (
        not nominal
        and c.drift_strength > 0
        and 0.5
        * (1 + math.erf(indexed_normal(c.seed, 0, tick, stream="pilot-shock") / math.sqrt(2)))
        < cfg.shock_probability
    )
    p, h, intervention, _, _ = _advance(
        state.positions, state.headings, state.target, c, tick, disturbed=shocked
    )
    return p, h, intervention


def advance(
    state: PilotState,
    cfg: PilotConfig,
    *,
    nominal: bool,
    committed: tuple[FloatArray, FloatArray, bool] | None = None,
) -> dict[str, Any]:
    p, h, intervention = (
        motion_step(state, cfg, nominal=nominal) if committed is None else committed
    )
    state.tick += 1
    state.positions, state.headings = p, h
    assimilation_s = 0.0
    if state.tick % cfg.sample == 0:
        received = True
        if not nominal:
            loss = 0.5 * (
                1
                + math.erf(
                    indexed_normal(cfg.mapping.seed, 0, state.tick, stream="pilot-loss")
                    / math.sqrt(2)
                )
            )
            received = loss >= cfg.mapping.dropout_prob
        state.receipts.append({"tick": state.tick, "position": p[0].tolist(), "received": received})
        if received:
            gp_started = time.perf_counter()
            state.gp.update(p, np.zeros(1))
            assimilation_s = time.perf_counter() - gp_started
    return {
        "tick": state.tick,
        "position": p[0].tolist(),
        "heading": float(h[0]),
        "target": state.target[0].tolist(),
        "intervention": intervention,
        "assimilation_s": assimilation_s,
    }


def predict_delivery(state: PilotState, cfg: PilotConfig) -> tuple[PilotState, PilotState]:
    predicted = state.clone()
    for _ in range(cfg.delay - 1):
        advance(predicted, cfg, nominal=True)
    validation_state = predicted.clone()
    advance(predicted, cfg, nominal=True)
    return validation_state, predicted


def greedy_target(state: PilotState, cfg: PilotConfig, grid: FloatArray) -> FloatArray:
    # Keep the historical B2 controller-rollout information-gain target selector.
    steps = min(cfg.sample - state.tick % cfg.sample, cfg.end - state.tick)
    return _select_targets(
        state.gp, state.positions, state.headings, grid, cfg.mapping, max(steps, 1)
    )


def continuation(
    state: PilotState,
    cfg: PilotConfig,
    grid: FloatArray,
    target: FloatArray | None = None,
    *,
    until: int | None = None,
) -> dict[str, Any]:
    """Full ordinary adaptive tail, including all future common service windows.

    Forecasts assume future ordinary decisions fit their fixed service slots.
    Execution records and rejects measured overruns; the nominal equivalence claim
    is conditional on no overrun. No future measured runtimes are supplied here.
    """
    s = state.clone()
    if target is not None:
        s.target = target.copy()
    trace: list[dict[str, Any]] = []
    policy_costs: list[float] = []
    stop = cfg.end if until is None else until
    while s.tick < stop:
        if s.tick % cfg.period == 0 and s.tick + cfg.delay < cfg.end:
            start = time.perf_counter()
            _, delivery = predict_delivery(s, cfg)
            s.pending_ordinary = (delivery.tick, greedy_target(delivery, cfg, grid))
            policy_costs.append(time.perf_counter() - start)
        trace.append(advance(s, cfg, nominal=True))
        if s.pending_ordinary is not None and s.tick == s.pending_ordinary[0]:
            s.target = s.pending_ordinary[1]
            s.pending_ordinary = None
    return {
        "cost": float(np.mean(s.gp.predict(grid, variance="latent").variance)),
        "state": s,
        "trace": trace,
        "future_policy_wall_s": policy_costs,
    }


def candidates(state: PilotState, cfg: PilotConfig, ordinary: FloatArray) -> list[FloatArray]:
    """Six total: retained target, greedy, and four bounded turning interventions."""
    angles = state.headings[0] + np.array([-math.pi / 2, -math.pi / 4, math.pi / 4, math.pi / 2])
    distance = cfg.mapping.max_speed * cfg.mapping.sample_period_s
    points = state.positions[0] + distance * np.column_stack((np.cos(angles), np.sin(angles)))
    inset = _usv_inset(cfg.mapping)
    points = np.clip(points, inset, np.asarray(cfg.mapping.domain) - inset)
    return [state.target.copy(), ordinary.copy(), *[p[None, :].copy() for p in points]]


def ordering(
    state: PilotState,
    cfg: PilotConfig,
    grid: FloatArray,
    family: list[FloatArray],
    method: str,
    previous: int | None = None,
) -> list[int]:
    ids = list(range(1, len(family)))
    if method == "random":
        return sorted(
            ids, key=lambda i: indexed_normal(cfg.mapping.seed, i, state.tick, stream="pilot-order")
        )
    if method == "rollout":

        def score(i: int) -> float:
            return float(
                continuation(
                    state, cfg, grid, family[i], until=min(cfg.end, state.tick + cfg.sample)
                )["cost"]
            )

        return sorted(ids, key=score)
    if method not in ("cheap", "reuse", "exhaustive"):
        return ids
    points = np.concatenate(family[1:])
    cross = state.gp.posterior_covariance(grid, points)
    var = np.diag(state.gp.posterior_covariance(points))
    gain = np.mean(cross**2, axis=0) / (var + state.gp.noise_variance + state.gp.jitter)
    travel = np.linalg.norm(points - state.positions[0], axis=1)
    result = sorted(ids, key=lambda i: (-gain[i - 1] / (1 + 0.02 * travel[i - 1]), i))
    if method == "reuse" and previous in result:
        result.remove(previous)
        result.insert(0, previous)
    return result


def search(
    state: PilotState,
    cfg: PilotConfig,
    grid: FloatArray,
    method: str,
    *,
    previous: int | None = None,
    exhaustive: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    stages: dict[str, float] = {}
    mark = time.perf_counter()
    validation, delivery = predict_delivery(state, cfg)
    stages["copy_and_delivery"] = time.perf_counter() - mark
    mark = time.perf_counter()
    ordinary = greedy_target(delivery, cfg, grid)
    stages["ordinary_policy"] = time.perf_counter() - mark
    mark = time.perf_counter()
    family = candidates(delivery, cfg, ordinary)
    stages["candidate_generation"] = time.perf_counter() - mark
    mark = time.perf_counter()
    prefixes: dict[int, dict[str, Any]] = {}
    if method == "reuse":
        # Incrementally reuse the short rollout used for ordering. Reusing a
        # suffix after a new receipt/state needs exact equality; never reuse a
        # stale objective or transfer a relative action's old value.
        for i in range(len(family)):
            prefixes[i] = continuation(
                delivery, cfg, grid, family[i], until=min(cfg.end, delivery.tick + cfg.sample)
            )
        order = sorted(range(1, len(family)), key=lambda i: (prefixes[i]["cost"], i))
    else:
        order = ordering(delivery, cfg, grid, family, method, previous)
    stages["features_and_ordering"] = time.perf_counter() - mark
    records: list[dict[str, Any]] = []
    best, baseline = (1 if method == "adaptive" else 0), None
    cache: dict[bytes, dict[str, Any]] = {}
    # Adaptive retention needs no expensive comparison because it executes the
    # ordinary policy itself. Every intervention must evaluate its incumbent.
    if method != "adaptive":
        for i in [0, *order]:
            if not exhaustive and time.perf_counter() - start >= cfg.work_budget_s:
                break
            if records and not exhaustive:
                # Prospective conservative estimate, NOT a hard preemption claim.
                remaining = cfg.work_budget_s - (time.perf_counter() - start)
                if remaining < 1.25 * max(r["wall_s"] for r in records):
                    break
            mark = time.perf_counter()
            key = family[i].tobytes()
            reused = method == "reuse" and key in cache
            try:
                if reused:
                    result = cache[key]
                elif i in prefixes:
                    result = continuation(prefixes[i]["state"], cfg, grid)
                else:
                    result = continuation(delivery, cfg, grid, family[i])
            except (ValueError, RuntimeError, FloatingPointError) as error:
                records.append(
                    {
                        "candidate": i,
                        "cost": None,
                        "wall_s": time.perf_counter() - mark,
                        "finished_at_s": time.perf_counter() - start,
                        "within_budget": False,
                        "reused": False,
                        "prefix_reused": False,
                        "future_policy_max_s": 0,
                        "failure": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            cache[key] = result
            elapsed = time.perf_counter() - start
            completed = exhaustive or elapsed <= cfg.work_budget_s
            records.append(
                {
                    "candidate": i,
                    "cost": result["cost"],
                    "wall_s": time.perf_counter() - mark,
                    "finished_at_s": elapsed,
                    "within_budget": completed,
                    "reused": reused,
                    "prefix_reused": i in prefixes,
                    "future_policy_max_s": max(result["future_policy_wall_s"], default=0),
                }
            )
            if i == 0 and completed:
                baseline = float(result["cost"])
            if completed and baseline is not None and result["cost"] < baseline - 1e-12:
                best, baseline = i, float(result["cost"])
            if not completed:
                break
    stages["candidate_rollouts"] = sum(r["wall_s"] for r in records)
    # Prepare every returned object, including the selected-command copy, before
    # stopping the worker timer. JSON serialization is offline evidence writing.
    prepared_result = {
        "validation": validation,
        "delivery": delivery,
        "family": family,
        "target": family[best].copy(),
        "selected": best,
        "records": records,
        "order": order,
        "stages": stages,
        "work_s": 0.0,
        "complete": method == "adaptive"
        or any(r["candidate"] == 0 and r["within_budget"] for r in records),
        "request_tick": state.tick,
        "method": method,
        "remaining_samples": cfg.end // cfg.sample - delivery.tick // cfg.sample,
    }
    work_s = time.perf_counter() - start
    stages["worker_bookkeeping"] = max(0.0, work_s - sum(stages.values()))
    prepared_result["work_s"] = work_s
    return prepared_result


def admission(
    result: dict[str, Any],
    actual: PilotState,
    committed: tuple[FloatArray, FloatArray, bool],
    cfg: PilotConfig,
    *,
    force_incomplete: bool = False,
) -> tuple[bool, str]:
    if force_incomplete or not result["complete"]:
        return False, "incomplete"
    if result["work_s"] > cfg.work_budget_s:
        return False, "over_budget"
    if actual.tick != result["request_tick"] + cfg.delay - 1:
        return False, "late"
    if actual.fingerprint() != result["validation"].fingerprint():
        return False, "stale_state_or_data"
    expected = result["delivery"]
    if not (
        np.array_equal(committed[0], expected.positions)
        and np.array_equal(committed[1], expected.headings)
    ):
        return False, "stale_committed_command"
    target = result["target"]
    if (
        target.shape != (1, 2)
        or not np.all(np.isfinite(target))
        or np.any(target < 0)
        or np.any(target > cfg.mapping.domain)
    ):
        return False, "infeasible"
    return True, "accepted"


def run_episode(
    cfg: PilotConfig,
    method: str,
    *,
    diagnostic: bool = False,
    diagnostic_budgets: tuple[float, ...] = (),
) -> dict[str, Any]:
    setup_started = time.perf_counter()
    grid, state = query_grid(cfg.mapping), initial_state(cfg)
    setup_s = time.perf_counter() - setup_started
    trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    previous: int | None = None
    started = time.perf_counter()
    gp_online_s = 0.0
    busy_until = 0.0
    skipped_requests: list[dict[str, Any]] = []
    while state.tick < cfg.end:
        if (
            state.tick % cfg.period == 0
            and state.tick + cfg.delay < cfg.end
            and state.tick * cfg.mapping.dt < busy_until
        ):
            skipped_requests.append({"tick": state.tick, "busy_until_s": busy_until})
        if (
            state.tick % cfg.period == 0
            and state.tick + cfg.delay < cfg.end
            and state.tick * cfg.mapping.dt >= busy_until
        ):
            pending = search(state, cfg, grid, method, previous=previous)
            busy_until = state.tick * cfg.mapping.dt + pending["work_s"]
            if diagnostic:
                # Offline diagnostic must never influence an executed target or
                # charge free work to one deployed arm. Record its cost separately.
                d = search(state, cfg, grid, "exhaustive", exhaustive=True)
                record = serializable_search(d)
                record["orders"] = []
                for budget in diagnostic_budgets:
                    from dataclasses import replace

                    bounded = replace(cfg, work_budget_s=budget)
                    for order_method in ("cheap", "random", "rollout", "reuse"):
                        trial = search(state, bounded, grid, order_method, previous=previous)
                        order_record = serializable_search(trial)
                        order_record["budget_s"] = budget
                        order_record["admissible_worker"] = (
                            trial["complete"] and trial["work_s"] <= budget
                        )
                        record["orders"].append(order_record)
                diagnostics.append(record)
        committed = motion_step(state, cfg, nominal=False)
        ready = pending is not None and state.tick == pending["request_tick"] + cfg.delay - 1
        accepted, reason, admission_s = False, "pending", 0.0
        if ready:
            check = time.perf_counter()
            assert pending is not None
            accepted, reason = admission(pending, state, committed, cfg)
            prepared = pending["target"].copy() if accepted else state.target.copy()
            admission_s = time.perf_counter() - check
            busy_until = max(busy_until, state.tick * cfg.mapping.dt + admission_s)
            if admission_s > cfg.mapping.dt:
                accepted, reason = False, "admission_overrun"
        trace.append(advance(state, cfg, nominal=False, committed=committed))
        gp_online_s += trace[-1]["assimilation_s"]
        if ready:
            assert pending is not None
            event = serializable_search(pending)
            event.update(
                {
                    "reason": reason,
                    "activated": accepted,
                    "activation_tick": state.tick if accepted else None,
                    "release_tick": state.tick,
                    "admission_s": admission_s,
                    "elapsed_compute_s": pending["work_s"] + admission_s,
                    "worker_finished_time_s": pending["request_tick"] * cfg.mapping.dt
                    + pending["work_s"],
                    "elapsed_availability_s": cfg.release_delay_s,
                    "reserved_wait_s": max(
                        0, cfg.release_delay_s - pending["work_s"] - admission_s
                    ),
                }
            )
            event["worker_overrun"] = pending["work_s"] > cfg.work_budget_s
            events.append(event)
            if accepted:
                state.target = prepared
                previous = pending["selected"]
            pending = None
    variance = state.gp.predict(grid, variance="latent").variance
    return {
        "schema": "learned-replanning-pilot-v1",
        "config": asdict(cfg),
        "method": method,
        "status": "completed",
        "deadline_s": cfg.mapping.duration_s,
        "terminal_tick": state.tick,
        "terminal_variance": float(np.mean(variance)),
        "trace": trace,
        "receipts": state.receipts,
        "events": events,
        "diagnostics": diagnostics,
        "setup_s": setup_s,
        "sensor_gp_assimilation_s": gp_online_s,
        "skipped_requests": skipped_requests,
        "total_wall_s": time.perf_counter() - started,
        "samples_received": state.gp.observation_count,
        "single_robot_separation": None,
    }


def serializable_search(result: dict[str, Any]) -> dict[str, Any]:
    return {
        k: result[k]
        for k in (
            "selected",
            "records",
            "order",
            "stages",
            "work_s",
            "complete",
            "request_tick",
            "method",
        )
    } | {
        "delivery_tick": result["delivery"].tick,
        "delivery_fingerprint": result["delivery"].fingerprint(),
        "delivery_position": result["delivery"].positions.tolist(),
        "delivery_heading": result["delivery"].headings.tolist(),
        "delivery_receipts": result["delivery"].gp._x.tolist(),
        "remaining_samples": result["remaining_samples"],
        "family": [p.tolist() for p in result["family"]],
        "validation_fingerprint": result["validation"].fingerprint(),
    }


def save_json(path: Any, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
