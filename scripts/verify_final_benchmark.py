"""Independently audit a frozen native study without importing production code.

The oracle uses scalar LOS/Euler geometry and a dense squared-exponential GP
solve. It verifies executed trajectories and recorded active/chosen forecasts,
not the scores of every discarded candidate. Outputs are always write-once.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402
from scipy.linalg import solve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOL = 2e-8


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def close(first: Any, second: Any, tolerance: float = TOL) -> bool:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    return bool(
        a.shape == b.shape
        and np.all(np.isfinite(a))
        and np.all(np.isfinite(b))
        and np.allclose(a, b, rtol=0, atol=tolerance)
    )


def field_values(points: Any, specification: dict[str, Any]) -> np.ndarray:
    """Independent scalar evaluation of the recorded analytic environment."""
    ox, oy = specification["offset"]
    return np.asarray(
        [
            sum(
                a * math.sin(fx * (x - ox) + fy * (y - oy) + phase)
                for a, fx, fy, phase in specification["components"]
            )
            for x, y in points
        ]
    )


def gp_prediction(
    query: Any, sites: Any, labels: Any, profile: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Dense joint conditioning; no production kernels, factors or fantasies."""
    q = np.asarray(query, dtype=float).reshape(-1, 2)
    x = np.asarray(sites, dtype=float).reshape(-1, 2)
    signal, length = profile["signal_variance"], profile["length_scale"]
    if not len(x):
        return np.zeros(len(q)), np.full(len(q), signal)
    distances = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2)
    matrix = signal * np.exp(-distances / (2 * length**2))
    matrix += np.eye(len(x)) * (profile["noise_variance"] + signal * 1e-10)
    cross = signal * np.exp(-np.sum((x[:, None, :] - q[None, :, :]) ** 2, axis=2) / (2 * length**2))
    rhs = np.column_stack((np.asarray(labels, dtype=float), cross))
    solution = solve(matrix, rhs, assume_a="pos", check_finite=True)
    mean = cross.T @ solution[:, 0]
    variance = signal - np.sum(cross * solution[:, 1:], axis=0)
    if np.min(variance, initial=0) < -1e-8 * signal:
        raise ValueError("Independent GP variance is materially negative")
    return mean, np.maximum(variance, 0.0)


def segment_separation(points: Any, next_points: Any) -> float:
    rx, ry = points[0][0] - points[1][0], points[0][1] - points[1][1]
    dx = next_points[0][0] - points[0][0] - next_points[1][0] + points[1][0]
    dy = next_points[0][1] - points[0][1] - next_points[1][1] + points[1][1]
    norm = dx * dx + dy * dy
    fraction = min(1.0, max(0.0, -(rx * dx + ry * dy) / norm)) if norm else 0.0
    return math.hypot(rx + fraction * dx, ry + fraction * dy)


def native_step(
    points: Any, headings: Any, paths: Any, gate: dict[str, Any], *, hold: bool = False
) -> dict[str, Any]:
    """Scalar independent source equations and whole-segment command gate."""
    dt, speed, radius = gate["dt"], gate["max_speed"], gate["r_min"]
    xmin, xmax, ymin, ymax = gate["bounds"]
    initial_distance = segment_separation(points, points)
    if any(not (xmin <= x <= xmax and ymin <= y <= ymax) for x, y in points):
        raise ValueError("Initial position outside center bounds")
    if initial_distance < gate["min_separation"] - 1e-12:
        raise ValueError("Initial pair separation violation")
    commands, new_points, new_headings = [], [], []
    for (x, y), heading, (start, end) in zip(points, headings, paths, strict=True):
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        cross_track = -math.sin(angle) * (x - start[0]) + math.cos(angle) * (y - start[1])
        reference = float(np.float32(angle - math.atan(cross_track / 0.2)))
        yaw = math.atan2(math.sin(heading), math.cos(heading))
        error = reference - yaw
        if error > math.pi:
            error -= 2 * math.pi
        elif error < -math.pi:
            error += 2 * math.pi
        velocity = 0.0 if hold else speed
        omega = max(-velocity / radius, min(velocity / radius, 10.0 * error))
        commands.append([velocity, omega])
        new_points.append(
            [x + dt * velocity * math.cos(heading), y + dt * velocity * math.sin(heading)]
        )
        new_headings.append(heading + dt * omega)
    reason = "explicit_hold" if hold else "accepted"
    if not hold and any(not (xmin <= x <= xmax and ymin <= y <= ymax) for x, y in new_points):
        reason = "boundary_hold"
    elif not hold and segment_separation(points, new_points) < gate["min_separation"]:
        reason = "separation_hold"
    if reason != "accepted":
        commands, new_points, new_headings = [[0.0, 0.0], [0.0, 0.0]], points, headings
    return {
        "applied_commands": commands,
        "predicted_positions": new_points,
        "predicted_headings": new_headings,
        "reason": reason,
        "accepted": reason == "accepted",
        "min_segment_separation": segment_separation(points, new_points),
    }


def forecast(
    points: Any, headings: Any, paths: Any, profile: dict[str, Any], current: int, deadline: int
) -> dict[str, Any]:
    positions, angles = points, headings
    sites, ticks, robots, holds = [], [], [], 0
    for tick in range(current + 1, deadline + 1):
        motion = native_step(positions, angles, paths, profile["gate"])
        positions, angles = motion["predicted_positions"], motion["predicted_headings"]
        holds += not motion["accepted"]
        if tick % profile["sensing_ticks"] == 0:
            sites.extend(positions)
            ticks.extend([tick, tick])
            robots.extend([0, 1])
    return {
        "sample_sites": sites,
        "sample_ticks": ticks,
        "sample_robot_ids": robots,
        "gate_holds": holds,
    }


def _forecast_score(
    record: dict[str, Any], past: list[dict[str, Any]], profile: dict[str, Any]
) -> tuple[float, float]:
    sites = [r["xy"] for r in past] + record["sample_sites"]
    _, variance = gp_prediction(profile["query"], sites, [0.0] * len(sites), profile)
    return float(np.mean(variance)), float(np.max(variance))


def _candidate_valid(
    chosen: Any,
    active: Any,
    points: Any,
    profile: dict[str, Any],
    current: int,
    deadline: int,
    adaptive: bool,
) -> bool:
    xmin, xmax, ymin, ymax = profile["gate"]["bounds"]
    distance = max(
        math.hypot(xmax - xmin, ymax - ymin),
        profile["gate"]["max_speed"] * profile["gate"]["dt"] * (deadline - current),
        1.0,
    )
    changed = 0
    for robot in range(2):
        if close(chosen[robot], active[robot]):
            continue
        changed += 1
        x, y = points[robot]
        choices = [
            [
                [x, y],
                [
                    x + distance * math.cos(i * math.pi / 4),
                    y + distance * math.sin(i * math.pi / 4),
                ],
            ]
            for i in range(8)
        ]
        if not any(close(chosen[robot], candidate) for candidate in choices):
            return False
    return adaptive or changed <= 1


def verify_record(
    raw: dict[str, Any], profile: dict[str, Any], method: str, fixed_delay: float | None
) -> dict[str, Any]:
    errors: list[str] = []

    def require(condition: Any, message: str) -> None:
        if not condition:
            errors.append(message)

    metrics: dict[str, Any] = {"status": raw.get("status"), "target_met": False}
    warning_events: list[dict[str, Any]] = []
    try:
        require(raw["profile"] == profile, "profile differs from frozen case")
        settings = raw["settings"]
        for key in (
            "gate",
            "deadline_ticks",
            "sensing_ticks",
            "target",
            "length_scale",
            "signal_variance",
            "noise_variance",
            "minimum_improvement",
            "planning_budget_s",
            "added_latency_s",
            "seed",
            "adaptive_lookahead_epochs",
        ):
            require(settings[key] == profile[key], f"settings mismatch: {key}")
        require(settings["method"] == method, "method mismatch")
        require(settings["fixed_delay_s"] == fixed_delay, "timing schedule mismatch")
        for key in ("initial_positions", "initial_headings", "initial_paths", "query"):
            require(close(raw[key], profile[key]), f"initial data mismatch: {key}")
        require(raw["motion_holds"] == profile["motion_holds"], "injected holds differ")
        require(raw["measurement_losses"] == [], "unplanned measurement losses")
        completed = raw["status"] == "completed"
        require(raw["status"] in ("completed", "failed"), "unknown execution status")
        if not completed:
            require(bool(raw.get("failure")), "failed record lacks failure reason")
        motion, receipts, decisions, beliefs = (
            raw[k] for k in ("motion", "receipts", "decisions", "beliefs")
        )
        end = len(motion)
        deadline, period, dt = (
            profile["deadline_ticks"],
            profile["sensing_ticks"],
            profile["gate"]["dt"],
        )
        step_ns = round(dt * 1e9)
        require(
            end == deadline if completed else 0 <= end <= deadline,
            "execution prefix length differs from status/deadline",
        )
        positions = [profile["initial_positions"]]
        headings = [profile["initial_headings"]]
        for expected_tick, record in enumerate(motion, 1):
            require(record["tick"] == expected_tick, "nonconsecutive physical clock")
            step = native_step(
                positions[-1],
                headings[-1],
                record["paths"],
                profile["gate"],
                hold=expected_tick in profile["motion_holds"],
            )
            for key in (
                "applied_commands",
                "predicted_positions",
                "predicted_headings",
                "min_segment_separation",
            ):
                require(close(record[key], step[key]), f"motion {expected_tick}: {key}")
            require(record["reason"] == step["reason"], f"motion {expected_tick}: gate reason")
            require(record["accepted"] == step["accepted"], f"motion {expected_tick}: acceptance")
            positions.append(record["predicted_positions"])
            headings.append(record["predicted_headings"])
        expected_pairs = [(tick, robot) for tick in range(0, end + 1, period) for robot in (0, 1)]
        require(len(receipts) == len(expected_pairs), "missing/extra sensor receipts")
        noise = np.random.default_rng(profile["seed"]).normal(
            0.0, math.sqrt(profile["noise_variance"]), (deadline // period + 1, 2)
        )
        for receipt, (tick, robot) in zip(receipts, expected_pairs, strict=False):
            require(
                receipt["robot"] == robot and receipt["frame"] == "world",
                "receipt robot/order/frame mismatch",
            )
            require(
                receipt["acquired_ns"] == receipt["received_ns"] == tick * step_ns,
                "receipt acquisition/delivery timestamp mismatch",
            )
            require(close(receipt["xy"], positions[tick][robot]), "receipt pose mismatch")
            expected_value = field_values([positions[tick][robot]], profile["field"])[0]
            expected_value += noise[tick // period, robot]
            require(close(receipt["value"], expected_value), "field or keyed noise mismatch")
        require(len(beliefs) == end // period + 1, "missing/extra belief snapshots")
        for belief, tick in zip(beliefs, range(0, end + 1, period), strict=False):
            past = receipts[: 2 * (tick // period + 1)]
            _, variance = gp_prediction(
                profile["query"], [r["xy"] for r in past], [r["value"] for r in past], profile
            )
            require(
                belief["tick"] == tick and close(belief["time_s"], tick * dt),
                "belief clock mismatch",
            )
            require(belief["observation_count"] == len(past), "belief receipt count mismatch")
            require(
                close(belief["positions"], positions[tick])
                and close(belief["headings"], headings[tick]),
                "belief pose mismatch",
            )
            require(
                close(belief["mean_variance"], np.mean(variance))
                and close(belief["max_variance"], np.max(variance)),
                "belief GP mismatch",
            )
            require(
                belief["target_met"] == (float(np.mean(variance)) <= profile["target"]),
                "belief target status mismatch",
            )

        events_by_tick: dict[int, dict[str, Any]] = {}
        for event in decisions:
            tick = event["requested_tick"]
            require(tick not in events_by_tick, "duplicate decision request")
            require(
                type(tick) is int and 0 <= tick < deadline and tick % period == 0,
                "decision outside original sensing clock",
            )
            events_by_tick[tick] = event
        require(
            [e["requested_tick"] for e in decisions] == sorted(events_by_tick),
            "decisions not ordered",
        )
        active = profile["initial_paths"]
        pending: dict[str, Any] | None = None
        outcomes: Counter[str] = Counter()
        for tick in range(end + 1):
            # A decision available at this epoch changes only the following motion.
            if pending is not None and pending["activation_tick"] <= tick:
                if pending["outcome"] == "activated":
                    active = pending["plan"]["chosen_paths"]
                pending = None
            should_request = (
                method != "fixed_route"
                and pending is None
                and tick < deadline
                and tick % period == 0
            )
            # A failure inside planning may leave no completed decision at the final prefix tick.
            may_fail_here = not completed and tick == end
            require(
                (tick in events_by_tick) == should_request or may_fail_here,
                f"unexpected/missing decision request at {tick}",
            )
            if tick in events_by_tick:
                event = events_by_tick[tick]
                compute = event["compute_s"]
                require(
                    isinstance(compute, (int, float)) and math.isfinite(compute) and compute >= 0,
                    "invalid measured compute time",
                )
                elapsed = (compute if fixed_delay is None else fixed_delay) + profile[
                    "added_latency_s"
                ]
                due, expiry = tick + math.ceil(elapsed / dt), min(tick + period, deadline)
                require(
                    event["activation_tick"] == due and event["expires_tick"] == expiry,
                    "decision activation/expiry clock mismatch",
                )
                require(
                    close(event["available_time_s"], tick * dt + elapsed)
                    and close(event["decision_delay_s"], elapsed)
                    and close(event["charged_delay_s"], (due - tick) * dt),
                    "decision delay accounting mismatch",
                )
                require(
                    close(event["added_latency_s"], profile["added_latency_s"]),
                    "decision added latency mismatch",
                )
                plan = event["plan"]
                adaptive = method == "native_adaptive"
                scoring_end = (
                    min((tick // period + profile["adaptive_lookahead_epochs"]) * period, deadline)
                    if adaptive
                    else deadline
                )
                chosen = plan["chosen_paths"]
                require(
                    _candidate_valid(
                        chosen, active, positions[tick], profile, tick, scoring_end, adaptive
                    ),
                    "chosen path outside candidate fan",
                )
                changed = [r for r in (0, 1) if not close(chosen[r], active[r], 1e-12)]
                if adaptive:
                    require(plan["changed_robots"] == changed, "adaptive changed robot mismatch")
                    require(plan["scoring_tick"] == scoring_end, "adaptive horizon mismatch")
                else:
                    require(
                        plan["changed_robot"] == (changed[0] if changed else None),
                        "recovery changed robot mismatch",
                    )
                require(
                    plan["candidates_evaluated"] == (81 if adaptive else 17),
                    "candidate count mismatch",
                )
                past = [r for r in receipts if r["received_ns"] <= tick * step_ns]
                scores = []
                for label, lines in (("active", active), ("chosen", chosen)):
                    prediction = forecast(
                        positions[tick], headings[tick], lines, profile, tick, scoring_end
                    )
                    mean, maximum = _forecast_score(prediction, past, profile)
                    scores.append(mean)
                    if adaptive:
                        require(
                            close(plan[f"{label}_mean_variance"], mean),
                            f"{label} adaptive forecast variance mismatch",
                        )
                    else:
                        recorded = plan[f"{label}_forecast"]
                        for key in (
                            "sample_sites",
                            "sample_ticks",
                            "sample_robot_ids",
                            "gate_holds",
                        ):
                            require(
                                close(recorded[key], prediction[key]), f"{label} forecast {key}"
                            )
                        require(
                            close(recorded["mean_variance"], mean)
                            and close(recorded["max_variance"], maximum)
                            and close(recorded["target_margin"], profile["target"] - mean),
                            f"{label} forecast GP/margin mismatch",
                        )
                require(
                    close(plan["improvement"], scores[0] - scores[1]), "plan improvement mismatch"
                )
                require(scores[1] <= scores[0] + TOL, "chosen prediction worsens active objective")
                require(
                    not changed or plan["improvement"] > profile["minimum_improvement"],
                    "changed plan lacks required improvement",
                )
                if not adaptive:
                    require(
                        plan["warning"] == (profile["target"] - scores[0] < 0),
                        "warning sign mismatch",
                    )
                if due > end:
                    outcome = "deadline_expired" if completed else "pending"
                    delivery = None
                elif due >= expiry:
                    outcome, delivery = "expired", due
                elif elapsed > profile["planning_budget_s"]:
                    outcome, delivery = "over_budget", due
                elif method == "monitor_only":
                    outcome, delivery = "monitor_only", due
                elif method == "native_recovery" and not plan["warning"]:
                    outcome, delivery = "target_predicted_met", due
                elif not changed:
                    outcome, delivery = "retained", due
                else:
                    outcome, delivery = "activated", due
                require(
                    event["outcome"] == outcome and event["delivered_tick"] == delivery,
                    "decision outcome/delivery mismatch",
                )
                outcomes[outcome] += 1
                if method == "monitor_only" and outcome == "monitor_only":
                    warning_events.append(
                        {
                            "requested_tick": tick,
                            "available_time_s": due * dt,
                            "computed_ready_time_s": event["available_time_s"],
                            "negative": bool(plan["warning"]),
                            "margin": float(profile["target"] - scores[0]),
                        }
                    )
                pending = event
                if due <= tick:
                    if outcome == "activated":
                        active = chosen
                    pending = None
            if tick < end:
                require(
                    close(motion[tick]["paths"], active), f"route activation mismatch at {tick + 1}"
                )

        sites, labels = [r["xy"] for r in receipts], [r["value"] for r in receipts]
        mean, variance = gp_prediction(profile["query"], sites, labels, profile)
        summary = raw["summary"]
        rmse = float(
            np.sqrt(np.mean((mean - field_values(profile["query"], profile["field"])) ** 2))
        )
        success = completed and float(np.mean(variance)) <= profile["target"]
        require(summary["target_met"] == success, "summary target status mismatch")
        if completed:
            require(
                summary["tick"] == deadline and close(summary["time_s"], deadline * dt),
                "terminal clock mismatch",
            )
            require(summary["observation_count"] == len(receipts), "terminal sample count mismatch")
            require(
                close(summary["positions"], positions[-1])
                and close(summary["headings"], headings[-1]),
                "terminal pose mismatch",
            )
            require(
                close(summary["mean_variance"], np.mean(variance))
                and close(summary["max_variance"], np.max(variance))
                and close(summary["map_rmse"], rmse),
                "terminal GP/RMSE mismatch",
            )
            require(
                summary["activated_plans"] == outcomes["activated"], "activation total mismatch"
            )
            require(
                summary["rejected_plans"]
                == sum(outcomes[k] for k in ("expired", "over_budget", "deadline_expired")),
                "rejection total mismatch",
            )
            require(
                close(summary["planning_compute_s"], sum(d["compute_s"] for d in decisions)),
                "planning compute total mismatch",
            )
            require(
                summary["gate_holds"] == sum(m["reason"] != "accepted" for m in motion),
                "gate hold total mismatch",
            )
        xmin, xmax, ymin, ymax = profile["pool_bounds"]
        dx, dy = np.meshgrid(np.linspace(xmin, xmax, 45), np.linspace(ymin, ymax, 17))
        dense_query = np.column_stack((dx.ravel(), dy.ravel()))
        dense_mean, dense_variance = gp_prediction(dense_query, sites, labels, profile)
        metrics = {
            "status": raw["status"],
            "target_met": success,
            "complete_ticks": end,
            "receipt_count": len(receipts),
            "mean_variance": float(np.mean(variance)),
            "max_variance": float(np.max(variance)),
            "map_rmse": rmse,
            "dense_mean_variance": float(np.mean(dense_variance)),
            "dense_max_variance": float(np.max(dense_variance)),
            "dense_map_rmse": float(
                np.sqrt(np.mean((dense_mean - field_values(dense_query, profile["field"])) ** 2))
            ),
            "planning_compute_s": float(sum(d["compute_s"] for d in decisions)),
            "charged_delay_s": float(sum(d["charged_delay_s"] for d in decisions)),
            "decision_compute_s": [d["compute_s"] for d in decisions],
            "decision_outcomes": dict(outcomes),
            "path_length": float(
                sum(
                    math.dist(a, b)
                    for before, after in zip(positions[:-1], positions[1:], strict=True)
                    for a, b in zip(before, after, strict=True)
                )
            ),
            "minimum_separation": min(
                segment_separation(a, b) for a, b in zip(positions[:-1], positions[1:], strict=True)
            )
            if end
            else segment_separation(positions[0], positions[0]),
            "gate_holds": sum(m["reason"] != "accepted" for m in motion),
        }
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError) as error:
        errors.append(f"malformed or unverifiable prefix: {type(error).__name__}: {error}")
    return {
        "passed": not errors,
        "errors": errors,
        "metrics": metrics,
        "warning_events": warning_events,
    }


def expected_jobs(protocol: dict[str, Any]) -> dict[str, tuple[Any, ...]]:
    jobs: dict[str, tuple[Any, ...]] = {}
    methods = protocol["methods"]
    if len(methods) != len(set(methods)) or not methods:
        raise ValueError("Duplicate or missing protocol methods")
    case_ids = [p["case_id"] for p in protocol["profiles"]]
    if len(case_ids) != len(set(case_ids)) or not case_ids:
        raise ValueError("Duplicate or missing protocol geometries")
    schedules = [s["name"] for s in protocol["schedules"]]
    if len(schedules) != len(set(schedules)) or not schedules:
        raise ValueError("Duplicate or missing protocol schedules")
    for schedule in protocol["schedules"]:
        if not 0 < schedule["case_count"] <= len(case_ids):
            raise ValueError("Invalid scheduled geometry count")
        for profile in protocol["profiles"][: schedule["case_count"]]:
            for scenario, holds in protocol["scenarios"].items():
                for method in methods:
                    key = f"{schedule['name']}--{profile['case_id']}--{scenario}--{method}"
                    jobs[key] = (
                        {**profile, "motion_holds": holds},
                        method,
                        schedule["fixed_delay_s"],
                        scenario,
                        schedule["name"],
                    )
    return jobs


def verify_study(protocol_path: Path, run: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    results_path = run / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    protocol_hash = digest(protocol_path)
    if protocol.get("schema_version") != 1 or protocol.get("status") != "frozen":
        errors.append("Protocol is not a supported frozen version")
    if protocol_path.with_suffix(".sha256").read_text().strip() != protocol_hash:
        errors.append("Frozen protocol SHA256 mismatch")
    if results["protocol_sha256"] != protocol_hash:
        errors.append("Run references a different protocol")
    if not results.get("source_unchanged"):
        errors.append("Runner reports source drift")
    environment = json.loads((run / "environment.json").read_text(encoding="utf-8"))
    if environment.get("protocol_sha256") != protocol_hash:
        errors.append("Run environment references a different protocol")
    calibration_path = (ROOT / protocol["calibration_path"] / "calibration.json").resolve()
    if not calibration_path.is_relative_to(ROOT):
        raise ValueError("Calibration path escapes project")
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if digest(calibration_path) != protocol["calibration_sha256"]:
        errors.append("Calibration evidence changed since freeze")
    calibration_results = calibration_path.parent / "results.json"
    if digest(calibration_results) != calibration["results_sha256"]:
        errors.append("Calibration results hash mismatch")
    if not calibration["source_unchanged"] or calibration["cases"] < 12:
        errors.append("Calibration was incomplete or source changed")
    development = json.loads(calibration_results.read_text(encoding="utf-8"))
    values = [
        r["summary"]["mean_variance"] for r in development if r["method"] == "native_adaptive"
    ]
    if len(values) != calibration["cases"] or not close(values, calibration["values"]):
        errors.append("Calibration values differ from ordinary comparator outcomes")
    if not close(calibration["target"], np.quantile(values, 0.75, method="linear"), 1e-14):
        errors.append("Target differs from declared development-only quantile")
    if protocol["target"] != calibration["target"]:
        errors.append("Frozen target differs from calibration")
    for profile in protocol["profiles"]:
        if (
            profile["target"] != protocol["target"]
            or profile["adaptive_lookahead_epochs"] != calibration["horizon"]
        ):
            errors.append("Frozen case target/horizon differs from calibration")
    hashes = protocol["source_hashes"]
    required = {
        "scripts/run_final_benchmark.py",
        "scripts/verify_final_benchmark.py",
        "scripts/analyze_final_benchmark.py",
        "pyproject.toml",
        "uv.lock",
    }
    if not required.issubset(hashes):
        errors.append("Freeze omits required executable/analysis/dependency sources")
    current_sources = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("src/**/*.py")}
    if not current_sources.issubset(hashes):
        errors.append("Freeze omits production Python sources")
    for name, sha in hashes.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or digest(path) != sha:
            errors.append(f"Current source differs from freeze: {name}")
    archive_path = protocol_path.parent / "source_snapshot.zip"
    with zipfile.ZipFile(archive_path) as archive:
        if set(archive.namelist()) != set(hashes):
            errors.append("Source snapshot inventory differs from freeze")
        for name, sha in hashes.items():
            if (
                name not in archive.namelist()
                or hashlib.sha256(archive.read(name)).hexdigest() != sha
            ):
                errors.append(f"Snapshot hash mismatch: {name}")
    jobs = expected_jobs(protocol)
    rows = results["rows"]
    progress = [
        json.loads(line)
        for line in (run / "progress.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if progress != rows:
        errors.append("Progress journal differs from final results")
    recorded_files = {row["raw"] for row in rows}
    actual_files = {p.relative_to(run).as_posix() for p in (run / "raw").glob("*.json.gz")}
    if recorded_files != actual_files:
        errors.append("Raw file inventory differs from results")
    counts = Counter(row["id"] for row in rows)
    errors.extend(f"Duplicate execution: {name}" for name, count in counts.items() if count != 1)
    errors.extend(f"Missing execution: {name}" for name in sorted(jobs.keys() - counts.keys()))
    errors.extend(f"Unplanned execution: {name}" for name in sorted(counts.keys() - jobs.keys()))
    audited = []
    paths: set[str] = set()
    for row in rows:
        if row["id"] not in jobs:
            continue
        profile, method, delay, scenario, schedule = jobs[row["id"]]
        path = (run / row["raw"]).resolve()
        row_errors = []
        if row["raw"] in paths:
            row_errors.append("Raw file reused across executions")
        paths.add(row["raw"])
        try:
            if not path.is_relative_to(run.resolve()):
                raise ValueError("Raw path escapes run directory")
            if digest(path) != row["sha256"]:
                row_errors.append("Raw SHA256 mismatch")
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                raw = json.load(stream)
            for key, value in (
                ("case_id", profile["case_id"]),
                ("method", method),
                ("scenario", scenario),
                ("schedule", schedule),
            ):
                if row[key] != value:
                    row_errors.append(f"Manifest {key} mismatch")
            if raw["status"] != row["status"] or raw["summary"] != row["summary"]:
                row_errors.append("Raw summary/status differs from manifest")
            audit = verify_record(raw, profile, method, delay)
            row_errors.extend(audit["errors"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            row_errors.append(f"Unreadable raw evidence: {error}")
            audit = {
                "metrics": {"status": row.get("status"), "target_met": False},
                "warning_events": [],
            }
        audited.append(
            {
                "id": row["id"],
                "case_id": profile["case_id"],
                "method": method,
                "scenario": scenario,
                "schedule": schedule,
                "raw_sha256": row["sha256"],
                "passed": not row_errors,
                "errors": row_errors,
                "metrics": audit["metrics"],
                "warning_events": audit["warning_events"],
            }
        )
    return {
        "schema_version": 1,
        "passed": not errors and all(r["passed"] for r in audited),
        "protocol_sha256": protocol_hash,
        "results_sha256": digest(results_path),
        "errors": errors,
        "expected_executions": len(jobs),
        "observed_executions": len(rows),
        "failed_execution_count": sum(r.get("status") != "completed" for r in rows),
        "audited_executions": audited,
        "scope": "Independent scalar native motion, receipts, dense GP, active/chosen forecasts, "
        "timing and path activation; discarded candidates not independently reranked.",
        "limits": [
            "A failed mission is a target miss; unverifiable prefixes fail integrity.",
            "No hardware, ROS scheduling, calibrated probability or physical safety claim.",
            "Warning timestamps use delivered control ticks; continuous ready time also retained.",
            "Dense grid outcomes are diagnostics, not an alternate primary target.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_study(args.protocol.resolve(), args.run.resolve())
    write_once(args.out, result)
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "expected": result["expected_executions"],
                "observed": result["observed_executions"],
                "errors": len(result["errors"]),
                "invalid_records": sum(not r["passed"] for r in result["audited_executions"]),
            }
        )
    )
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
