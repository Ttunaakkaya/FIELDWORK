"""Audit a frozen recovery study using independent NumPy/stdlib equations.

No simulator, online GP, planner or controller implementation is imported. Near
ties in ordinary greedy scores are checked within the frozen covariance tolerance
and counted; saved rollout ranking still obeys its exact 1e-12 tie rule.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHYSICAL_ATOL = 1e-9
GP_ATOL = 1e-11


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: Any, expected: Any, message: str, atol: float = PHYSICAL_ATOL) -> None:
    a, b = np.asarray(actual), np.asarray(expected)
    check(a.shape == b.shape, f"{message}: shape {a.shape} != {b.shape}")
    check(np.all(np.isfinite(a)) and np.all(np.isfinite(b)), f"{message}: nonfinite")
    check(np.allclose(a, b, atol=atol, rtol=0), f"{message}: max error {np.max(abs(a - b))}")


def points(value: Any) -> Any:
    return np.asarray(value, dtype=float).reshape(-1, 2)


def normal(seed: int, robot: int, tick: int, stream: str) -> float:
    payload = f"v1|{seed}|{robot}|{tick}|{stream}".encode()
    hashed = hashlib.blake2b(payload, digest_size=16, person=b"attain-noise-v1").digest()
    return float(np.random.default_rng(int.from_bytes(hashed, "little")).standard_normal())


def seeds(seed: int) -> dict[str, int]:
    names = (
        "field_seed",
        "pose_seed",
        "measurement_noise_key",
        "evaluation_noise_key",
        "planner_tie_break_seed",
    )
    children = np.random.SeedSequence(seed).spawn(5)
    return {
        "master_seed": seed,
        "motion_key": seed,
        "dropout_key": seed,
        **{
            name: int(child.generate_state(1, dtype=np.uint64)[0])
            for name, child in zip(names, children, strict=True)
        },
    }


def field(query: Any, config: dict[str, Any]) -> Any:
    rng = np.random.default_rng(seeds(config["seed"])["field_seed"])
    extent = np.asarray(config["domain"])
    centers = rng.uniform(0.12, 0.88, size=(6, 2)) * extent
    widths = rng.uniform(0.09, 0.22, size=(6, 2)) * extent
    distance = (query[:, None, :] - centers[None, :, :]) / widths[None, :, :]
    bumps = np.exp(-0.5 * np.sum(distance**2, axis=2)) @ np.array([1.3, -1.1, 0.8, -0.9, 1.0, -0.7])
    unit = query / extent
    return bumps + 0.25 * np.sin(2 * np.pi * unit[:, 0]) * np.cos(2 * np.pi * unit[:, 1])


class Belief:
    """Dense covariance equations, distinct from online Cholesky/cache routines."""

    def __init__(self, config: dict[str, Any], sites: Any) -> None:
        self.config, self.sites = config, points(sites)
        self.noise = config["noise_std"] ** 2 + 1e-10 * config["signal_variance"]
        matrix = self.kernel(self.sites, self.sites) + self.noise * np.eye(len(self.sites))
        self.inverse = np.linalg.solve(matrix, np.eye(len(self.sites)))

    def kernel(self, left: Any, right: Any) -> Any:
        scaled = (left[:, None, :] - right[None, :, :]) / self.config["length_scale"]
        return self.config["signal_variance"] * np.exp(-0.5 * np.sum(scaled**2, axis=2))

    def covariance(self, left: Any, right: Any) -> Any:
        return self.kernel(left, right) - self.kernel(
            left, self.sites
        ) @ self.inverse @ self.kernel(self.sites, right)

    def variance(self, query: Any) -> Any:
        cross = self.kernel(query, self.sites)
        return np.maximum(
            self.config["signal_variance"] - np.sum((cross @ self.inverse) * cross, axis=1), 0
        )

    def mean(self, query: Any, labels: Any) -> Any:
        return self.kernel(query, self.sites) @ (self.inverse @ np.asarray(labels))


def separation(start: Any, end: Any) -> float:
    relative = start[0] - start[1]
    change = end[0] - start[0] - (end[1] - start[1])
    squared = float(change @ change)
    fraction = float(np.clip(-(relative @ change) / squared, 0, 1)) if squared else 0
    return float(np.linalg.norm(relative + fraction * change))


def wrap(value: Any) -> Any:
    return (value + np.pi) % (2 * np.pi) - np.pi


def move(
    start: Any,
    headings: Any,
    action: Any,
    config: dict[str, Any],
    tick: int,
    duration: float,
    *,
    nominal: bool = False,
) -> tuple[Any, Any, bool]:
    delta = action - start
    distance = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(distance[:, None], 1e-12)
    command = np.minimum(config["max_speed"], distance / config["dt"])[:, None] * direction
    if not nominal and config["drift_strength"]:
        command += config["drift_strength"] * np.asarray(
            [
                [normal(config["seed"], robot, tick, f"motion-{axis}") for axis in range(2)]
                for robot in range(2)
            ]
        )
    command *= np.minimum(
        1.0, config["max_speed"] / np.maximum(np.linalg.norm(command, axis=1), 1e-12)
    )[:, None]
    turned = np.where(
        np.linalg.norm(command, axis=1) > 1e-10, np.arctan2(command[:, 1], command[:, 0]), headings
    )
    displacement = command * duration
    for halves in range(25):
        end = start + (2.0**-halves) * displacement
        if (
            np.all(end >= 0)
            and np.all(end <= config["domain"])
            and separation(start, end) >= config["min_separation"] - 1e-10
        ):
            return end, turned, halves > 0
    return start.copy(), turned, True


def native_options(positions: Any, config: dict[str, Any]) -> Any:
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    directions = np.vstack((np.zeros((1, 2)), np.c_[np.cos(angles), np.sin(angles)]))
    radius = config["max_speed"] * config["dt"] * 4
    return np.clip(positions[:, None, :] + radius * directions[None, :, :], 0, config["domain"])


def audit_base_action(
    action: Any, positions: Any, sites: Any, query: Any, config: dict[str, Any]
) -> int:
    options = native_options(positions, config)
    flat = options.reshape(-1, 2)
    belief = Belief(config, sites)
    cross = belief.covariance(query, flat)
    covariance = belief.covariance(flat, flat)
    covariance = (covariance + covariance.T) * 0.5
    np.fill_diagonal(covariance, np.maximum(np.diag(covariance), 0))
    ties = 0
    for robot in range(2):
        ids = np.arange(robot * 9, (robot + 1) * 9)
        gains = np.mean(cross[:, ids] ** 2, axis=0) / (
            np.maximum(np.diag(covariance)[ids], 0) + belief.noise
        )
        if robot:
            gains[
                np.linalg.norm(options[robot] - action[0], axis=1) < config["min_separation"]
            ] = -math.inf
        matches = np.flatnonzero(np.all(options[robot] == action[robot], axis=1))
        check(len(matches) > 0, "B2 action outside native candidates")
        chosen = int(matches[0])
        best = np.max(gains)
        if np.isfinite(best):
            check(gains[chosen] >= best - GP_ATOL, "B2 action fails independent greedy ranking")
            ties += int(np.count_nonzero(gains >= best - GP_ATOL) > 1)
        else:
            check(chosen == 0, "B2 all-infeasible argmax fallback differs")
        index = int(ids[chosen])
        column = covariance[:, index].copy()
        denominator = max(float(covariance[index, index]), 0) + belief.noise
        cross -= np.outer(cross[:, index].copy(), column) / denominator
        covariance -= np.outer(column, column) / denominator
    return ties


def samples_before(result: dict[str, Any], time_s: float) -> list[dict[str, Any]]:
    return [
        sample
        for sample in result["samples"]
        if sample["time_s"] <= time_s and sample["assimilated"]
    ]


def audit_beliefs(result: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    nx, ny = config["grid_shape"]
    xs, ys = np.linspace(0, config["domain"][0], nx), np.linspace(0, config["domain"][1], ny)
    close(result["field"]["x"], xs, "query x", 0)
    close(result["field"]["y"], ys, "query y", 0)
    xx, yy = np.meshgrid(xs, ys)
    query = np.c_[xx.ravel(), yy.ravel()]
    truth = field(query, config)
    close(np.asarray(result["field"]["truth"]).ravel(), truth, "field truth", 1e-13)
    check(result["seed_manifest"] == seeds(config["seed"]), "seed manifest")
    motion = {row["time_s"]: row for row in result["motion"]}
    expected_keys = [(float(t), robot) for t in range(0, 21, 2) for robot in range(2)]
    samples = result["samples"]
    check(
        [(s["time_s"], s["robot_id"]) for s in samples] == expected_keys[: len(samples)],
        "sensor clock/order/budget",
    )
    check(len(samples) <= 22 and len(samples) % 2 == 0, "sensor attempt budget")
    if result["status"] == "completed":
        check(len(samples) == 22, "completed mission lost sensing opportunity")
        check([f["time_s"] for f in result["frames"]] == list(range(0, 21, 2)), "frame clock")
    for sample in samples:
        t, robot = sample["time_s"], sample["robot_id"]
        check(t in motion, "sample has no accepted pose")
        close(sample["actual_position"], motion[t]["positions"][robot], "sample pose", 0)
        tick = round(t / config["dt"])
        noise = config["noise_std"] * normal(
            seeds(config["seed"])["measurement_noise_key"], robot, tick, "measurement"
        )
        coin = 0.5 * (1 + math.erf(normal(config["seed"], robot, tick, "dropout") / math.sqrt(2)))
        close(sample["noise_innovation"], noise, "noise innovation", 0)
        close(sample["dropout_uniform"], coin, "dropout innovation", 0)
        check(sample["received"] == (coin >= config["dropout_prob"]), "dropout receipt")
        check(not sample["assimilated"] or sample["received"], "assimilated lost measurement")
        if sample["received"]:
            value = field(points([sample["actual_position"]]), config)[0] + noise
            close(sample["value"], value, "sensor value", 1e-13)
            if not sample["assimilated"]:
                check(
                    result["status"] == "failed"
                    and result["failure"]["phase"] == "gp_update"
                    and result["failure"]["time_s"] == t,
                    "unexplained rejected receipt",
                )
        else:
            check(sample["value"] is None, "lost measurement leaked value")
    largest = 0.0
    for frame in result["frames"]:
        known = samples_before(result, frame["time_s"])
        belief = Belief(config, [s["actual_position"] for s in known])
        variance = belief.variance(query)
        mean = belief.mean(query, [s["value"] for s in known])
        close(np.asarray(frame["std"]).ravel() ** 2, variance, "frame covariance", GP_ATOL)
        close(np.asarray(frame["mean"]).ravel(), mean, "frame mean", GP_ATOL)
        close(np.asarray(frame["error"]).ravel(), mean - truth, "frame error", GP_ATOL)
        close(frame["mean_variance"], np.mean(variance), "frame mean variance", GP_ATOL)
        close(frame["rmse"], np.sqrt(np.mean((mean - truth) ** 2)), "frame RMSE", GP_ATOL)
        largest = max(largest, float(np.max(abs(np.asarray(frame["std"]).ravel() ** 2 - variance))))
    check(bool(result["frames"]), "missing final belief")
    check(
        result["frames"][-1]["time_s"] == result["motion"][-1]["time_s"],
        "final belief time differs from last accepted pose",
    )
    summary = result["summary"]
    close(summary["mean_variance"], np.mean(variance), "final mean variance", GP_ATOL)
    close(summary["max_variance"], np.max(variance), "final maximum variance", GP_ATOL)
    close(summary["rmse"], np.sqrt(np.mean((mean - truth) ** 2)), "final RMSE", GP_ATOL)
    check(summary["samples_attempted"] == len(samples), "attempt count")
    check(summary["samples_received"] == sum(s["received"] for s in samples), "receipt count")
    check(summary["samples_assimilated"] == sum(s["assimilated"] for s in samples), "belief count")
    check(summary["samples_lost"] == sum(not s["received"] for s in samples), "loss count")
    return {
        "frames": len(result["frames"]),
        "samples": len(samples),
        "maximum_covariance_error": largest,
        "query": query,
    }


def audit_timing(
    result: dict[str, Any], config: dict[str, Any], schedule: dict[str, Any], method: str
) -> tuple[list[Any], dict[str, Any]]:
    decisions, events = result["decision_details"], result["decision_events"]
    check(
        result["decisions"] == [{k: v for k, v in d.items() if k != "table"} for d in decisions],
        "compact decision ledger diverges",
    )
    ticks = [d["request_tick"] for d in decisions]
    check(ticks == list(range(0, 4 * len(ticks), 4)) and len(ticks) <= 10, "decision request clock")
    if result["status"] == "completed":
        check(len(ticks) == 10, "missing completed decision")
    check(all(e["request_tick"] in ticks for e in events), "orphan decision event")
    check([e["time_s"] for e in events] == sorted(e["time_s"] for e in events), "event ordering")
    active = result["initial_positions"]
    motion = {row["time_s"]: row for row in result["motion"]}
    activations, counts = [], {}
    for d in decisions:
        request = d["request_tick"] * config["dt"]
        elapsed = d["decision_s"]
        check(math.isfinite(elapsed) and elapsed >= 0, "decision duration")
        delay = elapsed if schedule["fixed_delay_s"] is None else schedule["fixed_delay_s"]
        ready, expiry = request + delay, request + config["sample_period_s"]
        close(d["charged_delay_s"], delay, "charged delay", 0)
        close(d["ready_time_s"], ready, "readiness", 0)
        close(d["ready_tick"], ready / config["dt"], "readiness tick", 1e-12)
        close(d["expiry_tick"] * config["dt"], expiry, "expiry", 0)
        budget = schedule["acceptance_budget_s"]
        exceeded = budget is not None and elapsed > budget
        check(d["budget_exceeded"] == exceeded, "acceptance cap")
        action = np.asarray(d["selected_action"])
        valid = bool(
            action.shape == (2, 2)
            and np.all(np.isfinite(action))
            and np.all(action >= 0)
            and np.all(action <= config["domain"])
        )
        check(d["structurally_valid"] == valid, "action structural validation")
        expected = (
            "expired"
            if ready >= expiry
            else "budget_rejected"
            if exceeded
            else "invalid_rejected"
            if not valid
            else "activated"
        )
        pair = [e for e in events if e["request_tick"] == d["request_tick"]]
        check(
            pair and pair[0]["kind"] == "requested" and pair[0]["time_s"] == request,
            "request event missing/backdated",
        )
        check(pair[0]["previous_action"] == active, "previous active command")
        check(all(e["ready_time_s"] == ready for e in pair), "event readiness differs")
        if d["status"] == "pending":
            check(result["status"] == "failed" and len(pair) == 1, "unresolved completed decision")
            check(
                result["summary"]["completion_time_s"] <= min(ready, expiry),
                "overdue pending output",
            )
        else:
            check(d["status"] == expected and len(pair) == 2, "decision acceptance/expiry status")
            check(
                pair[1]["kind"] == expected and pair[1]["time_s"] == min(ready, expiry),
                "delivery not at actual availability/expiry",
            )
        activated = d["status"] == "activated"
        check(d["activation_time_s"] == (ready if activated else None), "activation time")
        check(
            d["activation_tick"] == (ready / config["dt"] if activated else None), "activation tick"
        )
        if activated:
            active = d["selected_action"]
            check(pair[1]["action"] == active, "activation action")
            activations.append((ready, active))
        close(d["positions"], motion[request]["positions"], "request pose", 0)
        close(d["headings"], motion[request]["headings"], "request heading", 0)
        check(d["request_observations"] == len(samples_before(result, request)), "request belief")
        check(d["method"] == method, "decision method")
        counts[d["status"]] = counts.get(d["status"], 0) + 1
    total = sum(d["decision_s"] for d in decisions)
    if result["status"] == "completed":
        close(result["summary"]["planning_s"], total, "complete planning cost", 1e-10)
    else:
        check(result["summary"]["planning_s"] >= total - 1e-10, "failed planning cost omitted")
    return activations, {
        "decisions": len(decisions),
        "delivery_statuses": counts,
        "recorded_decision_seconds": total,
    }


def audit_motion(
    result: dict[str, Any], config: dict[str, Any], case: dict[str, Any], activations: list[Any]
) -> dict[str, Any]:
    motion = result["motion"]
    close(result["initial_positions"], case["starts"], "initial positions", 0)
    close(motion[0]["positions"], case["starts"], "tick zero pose", 0)
    check(motion[0]["time_s"] == 0, "motion origin")
    lengths = np.zeros(2)
    minimum = separation(points(case["starts"]), points(case["starts"]))
    maximum = turns = 0.0
    interventions = splits = 0
    traces = {0.0: (0.0, minimum)}

    def command_at(time_s: float) -> Any:
        command = case["starts"]
        for when, action in activations:
            if when <= time_s:
                command = action
        return points(command)

    for tick, (before, after) in enumerate(zip(motion[:-1], motion[1:], strict=True), 1):
        t0, t1 = before["time_s"], after["time_s"]
        check(t0 == (tick - 1) * config["dt"], "motion physical tick gap")
        partial = t1 != tick * config["dt"]
        if partial:
            check(
                result["status"] == "failed"
                and after is motion[-1]
                and t0 < t1 < tick * config["dt"],
                "unexplained partial tick",
            )
        c = dict(config)
        pulse = case.get("pulse_ticks")
        if pulse and not pulse[0] <= tick <= pulse[1]:
            c["drift_strength"] = 0.0
        start, heading = points(before["positions"]), np.asarray(before["headings"])
        changes = [
            when
            for when, action in activations
            if t0 < when <= t1 and not np.array_equal(command_at(t0), action)
        ]
        pieces = after.get("pieces")
        control_index = after["control_event_index"]
        check(
            type(control_index) is int and 0 <= control_index < len(result["controls"]),
            "accepted motion control index",
        )
        control = result["controls"][control_index]
        check(
            control["phase"] == "execution"
            and control["tick"] == tick
            and control["success"]
            and control["time_s"] == t1,
            "accepted motion control provenance",
        )
        if pieces:
            splits += 1
            check(len(pieces) == (1 if partial else 2), "split piece count")
            check(len(changes) == 1, "split without one changed command")
            check(pieces[0]["end_time_s"] == changes[0], "split differs from readiness")
        else:
            check(not partial and not [when for when in changes if when < t1], "missing split")
            pieces = [
                {
                    "start_time_s": t0,
                    "end_time_s": t1,
                    "physical_tick": tick,
                    "positions_before": before["positions"],
                    "positions_after": after["positions"],
                    "headings_before": before["headings"],
                    "headings_after": after["headings"],
                    "targets": after["targets"],
                }
            ]
        peak = np.zeros(2)
        row_min, changed, row_turn = math.inf, False, 0.0
        for index, piece in enumerate(pieces):
            begin, end_time = piece["start_time_s"], piece["end_time_s"]
            duration = end_time - begin
            check(0 < duration <= config["dt"] and piece["physical_tick"] == tick, "piece clock")
            check(
                begin == (t0 if index == 0 else pieces[index - 1]["end_time_s"]), "piece time gap"
            )
            close(piece["positions_before"], start, "piece pose continuity", 0)
            close(piece["headings_before"], heading, "piece heading continuity", 0)
            action = command_at(begin)
            close(piece["targets"], action, "applied stale/new command", 0)
            prefix = bool(after.get("pieces")) and index == 0
            piece_control = (
                result["controls"][control_index - 1]
                if (len(pieces) == 2 and index == 0)
                else control
            )
            check(
                piece_control["phase"] == "execution"
                and piece_control["tick"] == tick
                and piece_control["success"]
                and piece_control["time_s"] == end_time,
                "piece control provenance",
            )
            close(piece_control["positions_before"], start, "piece control pose", 0)
            if after.get("pieces"):
                close(piece_control["start_time_s"], begin, "control start time", 1e-12)
                close(piece_control["duration_s"], duration, "control duration", 1e-12)
            predicted, turned, intervention = move(
                start, heading, action, c, tick, config["dt"] if prefix else duration
            )
            if prefix:
                predicted = start + duration / config["dt"] * (predicted - start)
            close(piece["positions_after"], predicted, "independent motion reconstruction", 1e-11)
            close(piece["headings_after"], turned, "independent headings", 1e-11)
            end = points(piece["positions_after"])
            check(
                np.all(end >= -PHYSICAL_ATOL)
                and np.all(end <= np.array(config["domain"]) + PHYSICAL_ATOL),
                "domain violation",
            )
            travel = np.linalg.norm(end - start, axis=1)
            speed = travel / duration
            closest = separation(start, end)
            check(np.max(speed) <= config["max_speed"] + PHYSICAL_ATOL, "speed violation")
            check(
                closest >= config["min_separation"] - PHYSICAL_ATOL,
                "continuous separation violation",
            )
            lengths += travel
            peak = np.maximum(peak, speed)
            row_min = min(row_min, closest)
            changed |= intervention
            row_turn = max(
                row_turn,
                float(np.max(abs(wrap(turned - heading)) / (config["dt"] if prefix else duration))),
            )
            start, heading = end, turned
        close(after["positions"], start, "recorded final piece pose", 0)
        close(after["headings"], heading, "recorded final piece heading", 1e-11)
        check(pieces[-1]["end_time_s"] == t1, "piece terminal time")
        close(after["speeds"], peak, "recorded piece peak speeds")
        close(after["segment_min_separation"], row_min, "recorded piece separation")
        check(after["safety_intervention"] == changed, "recorded filter intervention")
        maximum, minimum, turns = (
            max(maximum, float(np.max(peak))),
            min(minimum, row_min),
            max(turns, row_turn),
        )
        interventions += int(changed)
        traces[t1] = (float(sum(lengths)), minimum)
    summary = result["summary"]
    close(summary["path_length_per_robot"], lengths, "total piece distance")
    close(summary["path_length"], sum(lengths), "total path length")
    close(summary["min_separation"], minimum, "minimum separation")
    close(summary["max_speed_observed"], maximum, "peak speed")
    close(summary["max_turn_rate_observed"], turns, "peak turn rate")
    check(
        summary["safety_interventions"] == summary["control_interventions"] == interventions,
        "intervention count",
    )
    check(summary["completion_time_s"] == motion[-1]["time_s"], "last accepted time")
    if result["status"] == "completed":
        check(len(motion) == 41 and motion[-1]["time_s"] == 20.0, "mission deadline")
    else:
        check(
            result["failure"] and result["failure"]["last_executed_time_s"] == motion[-1]["time_s"],
            "failed state provenance",
        )
    for frame in result["frames"]:
        distance, closest = traces[frame["time_s"]]
        close(frame["path_length"], distance, "frame piece distance")
        close(frame["min_separation"], closest, "frame closest separation")
    return {"split_ticks": splits, "minimum_separation": minimum, "maximum_speed": maximum}


def audit_forecast(
    score: dict[str, Any],
    sites: Any,
    positions: Any,
    query: Any,
    config: dict[str, Any],
    tick: int,
    first_action: Any,
) -> dict[str, int]:
    check(score["mode"] == "geometry_tail", "unsupported forecast mode")
    if score["status"] == "rejected":
        check(
            score["failure"]
            and score["terminal_mean"] is None
            and score["terminal_variance"] is None,
            "rejected forecast claimed terminal score",
        )
        return {"accepted_forecasts": 0, "rejected_forecasts": 1, "greedy_near_ties": 0}
    check(score["status"] == "accepted" and score["failure"] is None, "forecast status")
    times = list(range(tick + 4, 41, 4))
    check(score["sample_ticks"] == times and score["terminal_time_s"] == 20.0, "forecast horizon")
    check(score["terminal_scoring_horizon"] == "original_deadline", "forecast objective")
    check(score["predicted_measurements"] == 2 * len(times), "forecast sample budget")
    check(score["observations_before"] == len(sites), "forecast initial belief count")
    check(score["observations_after"] == len(sites) + 2 * len(times), "forecast final belief count")
    check(
        len(score["actions"]) == len(score["paths"]) == len(score["sites"]) == len(times),
        "forecast stage count",
    )
    current, received, near_ties = positions.copy(), points(sites), 0
    closest, fastest = separation(current, current), 0.0
    inside = bool(np.all(current >= 0) and np.all(current <= config["domain"]))
    for index, (action, path, site) in enumerate(
        zip(score["actions"], score["paths"], score["sites"], strict=True)
    ):
        action = points(action)
        if index == 0:
            close(action, first_action, "forecast initial action", 0)
        else:
            near_ties += audit_base_action(action, current, received, query, config)
        expected = np.asarray([current + i / 4 * (action - current) for i in range(5)])
        close(path, expected, "geometric forecast path", 0)
        close(site, expected[-1], "forecast sample endpoint", 0)
        for before, after in zip(expected[:-1], expected[1:], strict=True):
            closest = min(closest, separation(before, after))
            fastest = max(
                fastest, float(np.max(np.linalg.norm(after - before, axis=1) / config["dt"]))
            )
            inside &= bool(
                np.all(after >= -1e-10) and np.all(after <= np.asarray(config["domain"]) + 1e-10)
            )
        current = expected[-1]
        received = np.vstack((received, current))
        if index == 0:
            close(
                score["next_mean"],
                np.mean(Belief(config, received).variance(query)),
                "forecast next mean",
                GP_ATOL,
            )
    variance = Belief(config, received).variance(query)
    close(score["terminal_variance"], variance, "candidate terminal covariance", GP_ATOL)
    close(score["terminal_mean"], np.mean(variance), "candidate terminal mean", GP_ATOL)
    close(score["terminal_max"], np.max(variance), "candidate terminal max", GP_ATOL)
    physical = score["physical"]
    close(physical["minimum_segment_separation"], closest, "proxy minimum separation")
    close(physical["maximum_speed"], fastest, "proxy maximum speed")
    check(physical["bounds_satisfied"] == inside, "proxy bounds diagnostic")
    violations = [
        name
        for name, bad in (
            ("bounds", not inside),
            ("separation", closest < config["min_separation"] - 1e-9),
            ("speed", fastest > config["max_speed"] + 1e-9),
        )
        if bad
    ]
    check(score["proxy_constraint_violations"] == violations, "proxy constraint diagnostic")
    check(score["physical_prediction_valid"] == (not violations), "proxy validity diagnostic")
    check(
        score["geometry_acceptance_scope"] == "computable_proxy_score_not_physical_safety",
        "proxy score overstated as safety",
    )
    return {"accepted_forecasts": 1, "rejected_forecasts": 0, "greedy_near_ties": near_ties}


def audit_warning(
    warning: dict[str, Any],
    result: dict[str, Any],
    config: dict[str, Any],
    query: Any,
    tick: int,
    method: str,
    base: Any,
) -> dict[str, int]:
    time_s = tick * config["dt"]
    motion = {row["time_s"]: row for row in result["motion"]}
    known = samples_before(result, time_s)
    sites = points([s["actual_position"] for s in known])
    current_mean = float(np.mean(Belief(config, sites).variance(query)))
    counts = audit_forecast(
        warning["forecast"], sites, points(motion[time_s]["positions"]), query, config, tick, base
    )
    nominal = warning["forecast"]["terminal_mean"]
    check(warning["nominal_terminal"] == nominal, "warning/forecast terminal mismatch")
    references = warning["references"]
    count = min(2, tick // 4) if method == "progress_warning" else 0
    check(len(references) == count, "warning reference history window")
    for reference, end_tick in zip(
        references, range(tick - 4 * (count - 1), tick + 1, 4), strict=True
    ):
        start_tick = end_tick - 4
        check(
            (reference["start_tick"], reference["end_tick"]) == (start_tick, end_tick),
            "reference interval indices",
        )
        start_time, end_time = start_tick * config["dt"], end_tick * config["dt"]
        start_sites = points([s["actual_position"] for s in samples_before(result, start_time)])
        end_sites = points([s["actual_position"] for s in samples_before(result, end_time)])
        positions = points(motion[start_time]["positions"])
        headings = np.asarray(motion[start_time]["headings"])
        nominal_sites = []
        for current_tick in range(start_tick + 1, end_tick + 1):
            record = motion[current_tick * config["dt"]]
            pieces = record.get("pieces")
            if pieces:
                first, second = pieces
                full, headings, _ = move(
                    positions,
                    headings,
                    points(first["targets"]),
                    config,
                    current_tick,
                    config["dt"],
                    nominal=True,
                )
                positions += ((first["end_time_s"] - first["start_time_s"]) / config["dt"]) * (
                    full - positions
                )
                positions, headings, _ = move(
                    positions,
                    headings,
                    points(second["targets"]),
                    config,
                    current_tick,
                    second["end_time_s"] - second["start_time_s"],
                    nominal=True,
                )
            else:
                positions, headings, _ = move(
                    positions,
                    headings,
                    points(record["targets"]),
                    config,
                    current_tick,
                    config["dt"],
                    nominal=True,
                )
            nominal_sites.append(positions.tolist())
        close(reference["nominal_tick_positions"], nominal_sites, "nominal progress replay", 1e-10)
        before = np.mean(Belief(config, start_sites).variance(query))
        after = np.mean(Belief(config, end_sites).variance(query))
        predicted = np.mean(Belief(config, np.vstack((start_sites, positions))).variance(query))
        close(reference["nominal_next_mean"], predicted, "reference posterior", GP_ATOL)
        close(reference["nominal_gain"], before - predicted, "reference nominal gain", GP_ATOL)
        close(reference["actual_gain"], before - after, "reference actual gain", GP_ATOL)
    denominator = sum(r["nominal_gain"] for r in references)
    usable = len(references) == 2 and denominator > 1e-12
    ratio = (
        float(np.clip(sum(r["actual_gain"] for r in references) / denominator, 0, 1))
        if usable
        else 1.0
    )
    close(warning["ratio"], ratio, "progress ratio", 1e-12)
    check(
        warning["ratio_status"] == ("two_intervals" if usable else "insufficient_or_degenerate"),
        "progress fallback status",
    )
    predicted = None if nominal is None else current_mean - ratio * (current_mean - nominal)
    if predicted is None:
        check(warning["progress_terminal"] is None, "missing forecast produced progress score")
    else:
        close(warning["progress_terminal"], predicted, "progress terminal", GP_ATOL)
    for kind, value in (("nominal", nominal), ("progress", predicted)):
        margin = None if value is None else config["target_mean_variance"] - value
        if margin is None:
            check(warning[kind + "_margin"] is None, "missing forecast produced margin")
        else:
            close(warning[kind + "_margin"], margin, "warning margin", GP_ATOL)
        check(
            warning[kind + "_warning"]
            == (value is not None and value > config["target_mean_variance"]),
            "warning threshold",
        )
    return {**counts, "progress_references": len(references)}


def audit_loss_decision(
    decision: dict[str, Any],
    result: dict[str, Any],
    config: dict[str, Any],
    query: Any,
    method: str,
) -> dict[str, int]:
    """Independently audit one-step loss scoring without importing the online scorer."""
    tick = decision["request_tick"]
    history = [sample for sample in result["samples"] if sample["time_s"] <= tick * config["dt"]]
    attempted = len(history)
    received = sum(bool(sample["received"]) for sample in history)
    invoke = received < attempted
    check(decision["search_invoked"] == invoke, "past-loss search trigger")
    check(decision["warning"] is None, "one-step loss score presented as deadline warning")
    check(
        decision["base_forecast"] is None and decision["selected_forecast"] is None,
        "one-step loss score presented as terminal forecast",
    )
    table = decision["table"]
    base, selected = points(decision["base_action"]), points(decision["selected_action"])
    if not invoke:
        check(table is None and decision["selected_index"] == 0, "uninvoked loss search table")
        close(selected, base, "ordinary B2 changed before observed loss", 0)
        return {"candidate_tables": 0}
    check(table is not None and table["mode"] == "receipt_one_interval", "loss table mode")
    objective = "all_received" if method == "loss_joint" else "receipt_weighted"
    check(table["objective"] == objective, "loss ranking objective")
    check(
        table["past_received"] == received and table["past_attempted"] == attempted,
        "loss table used future/incorrect receipt history",
    )
    a, b = received + 1, attempted - received + 1
    denominator = (a + b) * (a + b + 1)
    weights = np.asarray([b * (b + 1), a * b, a * b, a * (a + 1)]) / denominator
    close(table["subset_weights"], weights, "joint Beta receipt weights", 1e-15)
    positions = points(decision["positions"])
    headings = np.asarray(decision["headings"])
    sites = points([sample["actual_position"] for sample in history if sample["assimilated"]])
    actions = [base.copy()]
    for robot in range(2):
        for option in native_options(positions, config)[robot]:
            action = base.copy()
            action[robot] = option
            if not any(np.array_equal(action, existing) for existing in actions):
                actions.append(action)
    check(len(table["candidates"]) == len(actions) <= 17, "loss native candidate budget/order")
    best, best_score = None, None
    for index, (candidate, action) in enumerate(zip(table["candidates"], actions, strict=True)):
        check(candidate["id"] == f"action-{index:02d}", "loss candidate ID order")
        close(candidate["action"], action, "loss native candidate construction", 0)
        if candidate["status"] == "rejected":
            check(
                bool(candidate["failure"])
                and candidate["preview"] is None
                and candidate["subset_mean_variances"] is None
                and candidate["expected_mean_variance"] is None,
                "rejected loss candidate contains usable forecast",
            )
            continue
        check(
            candidate["status"] == "accepted" and candidate["failure"] is None,
            "loss candidate status",
        )
        current, heading = positions.copy(), headings.copy()
        preview = [current.copy()]
        for future_tick in range(tick + 1, tick + 5):
            current, heading, _ = move(
                current, heading, action, config, future_tick, config["dt"], nominal=True
            )
            preview.append(current.copy())
        close(candidate["preview"], preview, "loss candidate nominal preview", 1e-11)
        means = []
        for subset in ([], [0], [1], [0, 1]):
            conditioned = np.vstack((sites, current[subset]))
            means.append(float(np.mean(Belief(config, conditioned).variance(query))))
        close(candidate["subset_mean_variances"], means, "loss subset covariance", GP_ATOL)
        close(
            candidate["expected_mean_variance"],
            float(weights @ means),
            "loss weighted covariance",
            GP_ATOL,
        )
        score = (
            candidate["subset_mean_variances"][3]
            if method == "loss_joint"
            else candidate["expected_mean_variance"]
        )
        if best is None or score < best_score - 1e-12:
            best, best_score = index, score
    check(
        table["selected_index"] == decision["selected_index"] == best,
        "loss selection/B2-first tie rule",
    )
    check(
        table["fallback"] == ("ordinary_B2" if best is None else None),
        "loss all-rejected fallback provenance",
    )
    close(selected, base if best is None else actions[best], "loss selected action", 0)
    if best is not None:
        close(
            decision["selected_preview"],
            table["candidates"][best]["preview"],
            "loss selected preview provenance",
            0,
        )
    return {"candidate_tables": 1}


def audit_decisions(
    result: dict[str, Any], config: dict[str, Any], query: Any, method: str
) -> dict[str, int]:
    counts = {
        "accepted_forecasts": 0,
        "rejected_forecasts": 0,
        "greedy_near_ties": 0,
        "progress_references": 0,
        "candidate_tables": 0,
    }

    def accumulate(values: dict[str, int]) -> None:
        for key, value in values.items():
            counts[key] += value

    for decision in result["decision_details"]:
        tick = decision["request_tick"]
        samples = samples_before(result, tick * config["dt"])
        sites = points([s["actual_position"] for s in samples])
        positions, headings = points(decision["positions"]), np.asarray(decision["headings"])
        base, selected = points(decision["base_action"]), points(decision["selected_action"])
        counts["greedy_near_ties"] += audit_base_action(base, positions, sites, query, config)
        preview = [positions.copy()]
        for future_tick in range(tick + 1, tick + 5):
            positions, headings, _ = move(
                positions, headings, selected, config, future_tick, config["dt"], nominal=True
            )
            preview.append(positions)
        close(decision["selected_preview"], preview, "selected nominal preview", 1e-11)
        next_mean = np.mean(Belief(config, np.vstack((sites, positions))).variance(query))
        close(decision["request_next_mean"], next_mean, "selected preview GP", GP_ATOL)
        if method in ("loss_joint", "loss_receipt"):
            accumulate(audit_loss_decision(decision, result, config, query, method))
            continue
        warning = decision["warning"]
        if method in ("nominal_warning", "progress_warning", "monitor_only"):
            check(warning is not None, "missing warning computation")
            accumulate(audit_warning(warning, result, config, query, tick, method, base))
        else:
            check(warning is None, "unexpected warning computation")
        invoke = method == "geometry_rollout" or (
            method in ("nominal_warning", "progress_warning") and warning[method]
        )
        check(decision["search_invoked"] == invoke, "search gating")
        table = decision["table"]
        if not invoke:
            check(
                table is None and decision["selected_index"] == 0,
                "uninvoked search selected candidate",
            )
            close(selected, base, "ordinary action changed without search", 0)
            check(decision["selected_forecast"] is None, "uninvoked selected forecast")
            check(
                decision["base_forecast"] == (warning["nominal_terminal"] if warning else None),
                "uninvoked base forecast",
            )
            continue
        check(table is not None, "missing invoked search table")
        positions = points(decision["positions"])
        candidates = [base.copy()]
        for robot in range(2):
            for option in native_options(positions, config)[robot]:
                candidate = base.copy()
                candidate[robot] = option
                if not any(np.array_equal(candidate, other) for other in candidates):
                    candidates.append(candidate)
        check(len(table["candidates"]) == len(candidates) <= 17, "candidate budget/order count")
        best = None
        for index, (candidate, action) in enumerate(
            zip(table["candidates"], candidates, strict=True)
        ):
            check(candidate["id"] == f"action-{index:02d}", "candidate ID order")
            close(candidate["action"], action, "candidate native construction", 0)
            accumulate(
                audit_forecast(candidate["forecast"], sites, positions, query, config, tick, action)
            )
            if candidate["forecast"]["status"] == "accepted" and (
                best is None
                or candidate["forecast"]["terminal_mean"]
                < table["candidates"][best]["forecast"]["terminal_mean"] - 1e-12
            ):
                best = index
        check(
            table["selected_index"] == decision["selected_index"] == best,
            "rollout ranking/tie rule",
        )
        close(selected, base if best is None else candidates[best], "selected candidate", 0)
        check(table["base_forecast"] == table["candidates"][0]["forecast"], "base score provenance")
        check(table["base_reused"] == (warning is not None), "reused base provenance")
        if warning is not None:
            check(table["base_forecast"] == warning["forecast"], "reused warning differs")
        check(
            decision["base_forecast"] == table["base_forecast"]["terminal_mean"],
            "base summary score",
        )
        check(
            decision["selected_forecast"]
            == (None if best is None else table["candidates"][best]["forecast"]["terminal_mean"]),
            "selected summary score",
        )
        counts["candidate_tables"] += 1
    return counts


def audit_mission(
    result: dict[str, Any],
    case: dict[str, Any],
    config: dict[str, Any],
    schedule: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    """Audit one saved result; failed missions retain their actual partial history."""
    check(result["status"] in ("completed", "failed"), "unknown mission status")
    for key, value in config.items():
        check(result["config"][key] == value, f"case configuration differs: {key}")
    check(
        result["recovery"]["settings"]
        == {
            "method": method,
            "fixed_delay_s": schedule["fixed_delay_s"],
            "acceptance_budget_s": schedule["acceptance_budget_s"],
            "initial_positions": case["starts"],
            "disturbance_ticks": case.get("pulse_ticks"),
        },
        "execution settings differ from frozen case",
    )
    beliefs = audit_beliefs(result, config)
    activations, timing = audit_timing(result, config, schedule, method)
    motion = audit_motion(result, config, case, activations)
    decision = audit_decisions(result, config, beliefs.pop("query"), method)
    return {
        "status": result["status"],
        "belief": beliefs,
        "timing": timing,
        "motion": motion,
        "forecast": decision,
    }


def audit(protocol_path: Path, results_dir: Path, output: Path) -> dict[str, Any]:
    check(not output.exists(), "verification output already exists")
    started = perf_counter()
    result_path = results_dir / "results.json"
    evidence: dict[str, Any] = {
        "schema_version": 1,
        "passed": False,
        "missions": [],
        "errors": [],
        "raw_hashes": {},
        "results_sha256": digest(result_path),
        "independence": (
            "NumPy dense covariance equations and stdlib random-key/field/motion replay; "
            "no production GP, controller, planner or forecast imports."
        ),
        "greedy_tie_scope": "Ordinary B2 chosen score must be within1e-11 of the independent "
        "maximum; near ties counted. Saved rollout ranking uses exact1e-12.",
    }
    try:
        protocol = json.loads(protocol_path.read_text())
        data = json.loads(result_path.read_text())
        protocol_hash = digest(protocol_path)
        check(
            protocol_hash == protocol_path.with_suffix(".sha256").read_text().strip(),
            "protocol SHA256",
        )
        check(
            data["protocol"] == protocol and data["protocol_sha256"] == protocol_hash,
            "embedded protocol",
        )
        manifest_path = protocol_path.parent / "frozen-source.json"
        frozen = json.loads(manifest_path.read_text())
        check(data["frozen_source"] == frozen, "embedded source manifest")
        check(data["source_manifest_sha256"] == digest(manifest_path), "manifest SHA256")
        required = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py")}
        required |= {
            "scripts/run_recovery_study.py",
            "scripts/verify_recovery_confirmation.py",
            "pyproject.toml",
        }
        check(required <= frozen.keys(), "source manifest missing active dependency")
        for name, expected in frozen.items():
            relative = Path(name)
            check(
                not relative.is_absolute()
                and ".." not in relative.parts
                and relative.as_posix() == name
                and (ROOT / relative).resolve().is_relative_to(ROOT),
                f"unsafe source manifest path: {name}",
            )
            check(digest(ROOT / relative) == expected, f"frozen source changed: {name}")
        check(
            data["source_verification"] == {"before": True, "after": True, "changed_files": []},
            "runner source drift",
        )
        started_data = json.loads((results_dir / "started.json").read_text())
        for key in ("protocol", "protocol_sha256", "frozen_source", "source_manifest_sha256"):
            check(started_data[key] == data[key], f"pre-run provenance differs: {key}")
        check(
            data["hardware"]["mission_concurrency"] == 1
            and set(data["hardware"]["numeric_thread_environment"].values()) == {"1"},
            "run concurrency",
        )
        cases = {c["id"]: c for c in protocol["cases"]}
        schedules = {s["id"]: s for s in protocol["schedules"]}
        expected_order = []
        for schedule in protocol["schedules"]:
            selected = [c for c in protocol["cases"] if c["block"] in schedule["blocks"]]
            for index, case in enumerate(selected):
                rotation = index % len(protocol["methods"])
                methods = protocol["methods"][rotation:] + protocol["methods"][:rotation]
                expected_order.extend((schedule["id"], case["id"], method) for method in methods)
        actual_order = [(r["schedule"], r["case_id"], r["method"]) for r in data["missions"]]
        check(
            actual_order == expected_order[: len(actual_order)], "mission order/duplicate/omission"
        )
        check(len(expected_order) == protocol["planned_missions"], "protocol count")
        expected_files = {r["raw_path"] for r in data["missions"]}
        actual_files = {
            p.relative_to(results_dir).as_posix() for p in (results_dir / "raw").glob("*.gz")
        }
        check(expected_files == actual_files, "unindexed/missing raw mission")
        for entry in data["missions"]:
            identity = (entry["schedule"], entry["case_id"], entry["method"])
            try:
                relative = "raw/" + "--".join(identity) + ".json.gz"
                check(entry["raw_path"] == relative, "raw path differs from case identity")
                raw_path = results_dir / relative
                check(digest(raw_path) == entry["raw_sha256"], "raw SHA256 mismatch")
                raw = json.loads(gzip.decompress(raw_path.read_bytes()))
                case, schedule = cases[entry["case_id"]], schedules[entry["schedule"]]
                config = dict(protocol["config"], **case["config_overrides"])
                check(config["target_mean_variance"] == protocol["target"], "target changed")
                check(
                    entry["summary"] == raw["summary"] and entry["status"] == raw["status"],
                    "summary/status differs from raw",
                )
                check(
                    entry["block"] == case["block"] and entry["geometry_id"] == case["geometry_id"],
                    "cluster or stratum provenance",
                )
                expected_success = (
                    raw["status"] == "completed"
                    and raw["summary"]["mean_variance"] <= protocol["target"]
                )
                check(entry["success"] == expected_success, "target success classification")
                checks = audit_mission(raw, case, config, schedule, entry["method"])
                evidence["missions"].append({"identity": identity, **checks})
                evidence["raw_hashes"][relative] = entry["raw_sha256"]
            except Exception as error:
                evidence["errors"].append(
                    {
                        "identity": identity,
                        "reason": str(error),
                        "traceback": traceback.format_exc(),
                    }
                )
        check(
            data["complete"] and "execution_error" not in data and actual_order == expected_order,
            "incomplete study cannot pass confirmation",
        )
        check(not evidence["errors"], f"{len(evidence['errors'])} mission integrity failures")
        check(
            digest(result_path) == evidence["results_sha256"], "results changed during verification"
        )
        for name, expected in frozen.items():
            check(digest(ROOT / name) == expected, f"source changed during verification: {name}")
        evidence.update(
            passed=True,
            protocol_sha256=protocol_hash,
            source_manifest_sha256=digest(manifest_path),
            source_files_checked=len(frozen),
            missions_checked=len(evidence["missions"]),
        )
    except Exception as error:
        evidence["errors"].append({"reason": str(error), "traceback": traceback.format_exc()})
    evidence["elapsed_s"] = perf_counter() - started
    with output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = audit(args.protocol, args.results, args.output)
    print(
        json.dumps(
            {
                "passed": evidence["passed"],
                "missions": len(evidence["missions"]),
                "errors": len(evidence["errors"]),
                "elapsed_s": evidence["elapsed_s"],
            }
        )
    )
    if not evidence["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
