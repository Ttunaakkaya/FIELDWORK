"""Independent saved-evidence audit; never runs or imports the mission planner.

Run after serial timing finishes. Accept one or more completed batches and write
an exclusive new JSON artifact. Direct RBF posterior reconstruction uses only each
arm's own received observations, not the estimator or replay implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import sys
import time
import traceback
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packed(values: list[float]) -> bytes:
    return struct.pack("<" + "d" * len(values), *values)


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Audit:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.failures: list[dict[str, Any]] = []
        self.maxima: dict[str, float] = {}
        self.inputs: dict[str, str] = {}

    def check(self, condition: bool, category: str, context: str) -> None:
        self.counts[category] += 1
        if not condition:
            self.failures.append({"category": category, "context": context})

    def maximum(self, key: str, value: float) -> None:
        self.maxima[key] = max(self.maxima.get(key, 0.0), float(value))

    def source(self, path: Path) -> None:
        self.inputs[str(path.resolve())] = sha256(path)

    def numeric(self, actual: Any, expected: Any, category: str, context: str) -> None:
        actual_array, expected_array = np.asarray(actual), np.asarray(expected)
        if actual_array.shape != expected_array.shape:
            self.check(False, category, context + " shape mismatch")
            return
        difference = float(np.max(np.abs(actual_array - expected_array), initial=0))
        self.maximum(category + "_max_abs_error", difference)
        self.check(bool(np.isfinite(actual_array).all()) and difference <= 1e-10, category, context)


def arc_checks(audit: Audit, episode: dict[str, Any]) -> None:
    """Infer exact constant-curvature arc extrema from recorded endpoints/headings."""
    config = episode["config"]["mapping"]
    dt = config["dt"]
    point = episode["receipts"][0]["position"]
    heading = 0.0
    for row in episode["trace"]:
        context = f"{episode['id']} tick {row['tick']}"
        following = row["position"]
        dx, dy = following[0] - point[0], following[1] - point[1]
        chord = math.hypot(dx, dy)
        turn = wrap(row["heading"] - heading)
        extrema = [point, following]
        audit.check(abs(turn) <= config["max_turn_rate"] * dt + 1e-9, "turn_rate", context)
        if chord <= 1e-10:
            audit.check(abs(turn) <= 1e-9, "no_turn_on_spot", context)
            distance = 0.0
        else:
            tangent_error = abs(wrap(math.atan2(dy, dx) - heading - turn / 2))
            audit.check(tangent_error <= 1e-7, "forward_arc", context)
            curvature = 2 * math.sin(turn / 2) / chord
            distance = chord if abs(turn) <= 1e-10 else chord * turn / (2 * math.sin(turn / 2))
            audit.check(
                abs(curvature) <= config["max_turn_rate"] / config["max_speed"] + 1e-9,
                "curvature",
                context,
            )
            if abs(curvature) > 1e-9:
                center_x = point[0] - math.sin(heading) / curvature
                center_y = point[1] + math.cos(heading) / curvature
                low, high = sorted((heading, heading + turn))
                for multiple in range(
                    math.floor(low / (math.pi / 2)), math.ceil(high / (math.pi / 2)) + 1
                ):
                    angle = multiple * math.pi / 2
                    if low < angle < high:
                        extrema.append(
                            [
                                center_x + math.sin(angle) / curvature,
                                center_y - math.cos(angle) / curvature,
                            ]
                        )
        audit.check(distance <= config["max_speed"] * dt + 1e-9, "forward_speed", context)
        audit.check(
            all(-1e-7 <= p[j] <= config["domain"][j] + 1e-7 for p in extrema for j in (0, 1)),
            "exact_arc_domain",
            context,
        )
        audit.maximum("sensor_append_s", row.get("assimilation_s", 0))
        point, heading = following, row["heading"]


def audit_episode(audit: Audit, episode: dict[str, Any], protocol: dict[str, Any]) -> None:
    ident = episode["id"]
    audit.check(episode["status"] == "completed", "completed_episode", ident)
    if episode["status"] != "completed":
        return
    config = episode["config"]["mapping"]
    dt = config["dt"]
    end = round(config["duration_s"] / dt)
    stride = round(config["sample_period_s"] / dt)
    period = round(episode["config"]["request_period_s"] / dt)
    delay = round(episode["config"]["release_delay_s"] / dt)
    allowance = episode["config"]["work_budget_s"]
    audit.check(episode["terminal_tick"] == end, "original_deadline", ident)
    audit.check(episode["deadline_s"] == config["duration_s"], "original_deadline", ident)
    audit.check(
        [p["tick"] for p in episode["trace"]] == list(range(1, end + 1)), "physical_clock", ident
    )
    audit.check(
        [r["tick"] for r in episode["receipts"]] == list(range(0, end + 1, stride)),
        "sensing_clock",
        ident,
    )
    audit.check(
        episode["samples_received"] == sum(r["received"] for r in episode["receipts"]),
        "receipt_count",
        ident,
    )
    audit.check(episode["single_robot_separation"] is None, "single_robot_null_separation", ident)
    trace = {r["tick"]: r for r in episode["trace"]}
    for receipt in episode["receipts"]:
        if receipt["tick"]:
            audit.check(
                receipt["position"] == trace[receipt["tick"]]["position"],
                "receipt_at_actual_position",
                f"{ident} receipt {receipt['tick']}",
            )
    event_by_tick = {e["release_tick"]: e for e in episode["events"]}
    active = episode["trace"][0]["target"]
    expected_requests = [q for q in range(0, end, period) if q + delay < end]
    actual_requests = [e["request_tick"] for e in episode["events"]]
    skipped = [r["tick"] for r in episode["skipped_requests"]]
    audit.check(sorted(actual_requests + skipped) == expected_requests, "request_accounting", ident)
    for row in episode["trace"]:
        audit.check(
            row["target"] == active, "incumbent_held_until_release", f"{ident} tick{row['tick']}"
        )
        event = event_by_tick.get(row["tick"])
        if event is None:
            continue
        context = f"{ident} request {event['request_tick']}"
        audit.check(
            event["release_tick"] == event["request_tick"] + delay, "request_release_clock", context
        )
        audit.check(
            event["delivery_tick"] == event["release_tick"], "predicted_delivery_clock", context
        )
        audit.check(
            event["remaining_samples"] == end // stride - event["delivery_tick"] // stride,
            "remaining_sensing_resources",
            context,
        )
        audit.numeric(sum(event["stages"].values()), event["work_s"], "worker_ledger", context)
        audit.numeric(
            event["elapsed_compute_s"],
            event["work_s"] + event["admission_s"],
            "admission_ledger",
            context,
        )
        audit.numeric(
            event["worker_finished_time_s"],
            event["request_tick"] * dt + event["work_s"],
            "worker_occupancy",
            context,
        )
        audit.maximum("online_worker_s", event["work_s"])
        audit.maximum("admission_s", event["admission_s"])
        audit.check(
            event["worker_overrun"] == (event["work_s"] > allowance), "overrun_record", context
        )
        if not event["activated"]:
            audit.check(event["activation_tick"] is None, "rejection_no_activation", context)
            continue
        audit.check(event["reason"] == "accepted", "accepted_reason", context)
        audit.check(
            event["complete"] and event["work_s"] <= allowance and event["admission_s"] <= dt,
            "accepted_allowance",
            context,
        )
        audit.check(event["activation_tick"] == event["release_tick"], "activation_clock", context)
        validation_tick = event["release_tick"] - 1
        validation = trace[validation_tick]
        locations = [
            p
            for r in episode["receipts"]
            if r["received"] and r["tick"] <= validation_tick
            for p in r["position"]
        ]
        digest = hashlib.sha256(
            str(validation_tick).encode()
            + packed(validation["position"])
            + packed([validation["heading"]])
            + packed(active)
            + packed(locations)
        ).hexdigest()
        audit.check(
            digest == event["validation_fingerprint"], "accepted_actual_fingerprint", context
        )
        audit.check(
            row["position"] == event["delivery_position"][0]
            and row["heading"] == event["delivery_heading"][0],
            "committed_endpoint",
            context,
        )
        if episode["method"] != "adaptive":
            costs = {r["candidate"]: r["cost"] for r in event["records"] if r["within_budget"]}
            audit.check(
                0 in costs
                and event["selected"] in costs
                and costs[event["selected"]] <= costs[0] + 1e-12,
                "accepted_nominal_nonworsening",
                context,
            )
        active = event["family"][event["selected"]][0]
    for skipped_request in episode["skipped_requests"]:
        moment = skipped_request["tick"] * dt
        possible_ends = [0.0]
        for event in episode["events"]:
            if event["request_tick"] < skipped_request["tick"]:
                possible_ends.extend(
                    [
                        event["worker_finished_time_s"],
                        (event["release_tick"] - 1) * dt + event["admission_s"],
                    ]
                )
        audit.check(moment < max(possible_ends), "busy_worker_blocks_request", ident)
    for diagnostic in episode["diagnostics"]:
        costs = {
            r["candidate"]: r["cost"]
            for r in diagnostic["records"]
            if r["within_budget"] and r["cost"] is not None
        }
        audit.check(set(costs) == set(range(6)), "complete_six_candidate_oracle", ident)
        expected_orders = {
            (budget, method)
            for budget in protocol["budgets_s"]
            for method in ("cheap", "random", "rollout", "reuse")
        }
        actual_orders = {(r["budget_s"], r["method"]) for r in diagnostic["orders"]}
        audit.check(actual_orders == expected_orders, "complete_diagnostic_order_grid", ident)
        for order in diagnostic["orders"]:
            audit.numeric(
                sum(order["stages"].values()), order["work_s"], "diagnostic_worker_ledger", ident
            )
            audit.check(
                order["admissible_worker"]
                == (order["complete"] and order["work_s"] <= order["budget_s"]),
                "diagnostic_paid_budget_admissibility",
                ident,
            )
            audit.check(
                order["delivery_fingerprint"] == diagnostic["delivery_fingerprint"]
                and order["family"] == diagnostic["family"],
                "common_state_candidate_family",
                ident,
            )
            for record in order["records"]:
                if record["cost"] is not None:
                    audit.numeric(
                        record["cost"],
                        costs[record["candidate"]],
                        "same_candidate_nominal_cost",
                        ident,
                    )
    arc_checks(audit, episode)


def kernel(a: np.ndarray, b: np.ndarray, scale: float, signal: float) -> np.ndarray:
    return signal * np.exp(-np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2) / (2 * scale**2))


def direct_posterior(
    points: np.ndarray, labels: np.ndarray, query: np.ndarray, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    signal, scale = config["signal_variance"], config["length_scale"]
    if not len(points):
        return np.zeros(len(query)), np.full(len(query), signal)
    matrix = kernel(points, points, scale, signal)
    matrix += np.eye(len(points)) * (config["noise_std"] ** 2 + 1e-10 * signal)
    cross = kernel(query, points, scale, signal)
    mean = cross @ np.linalg.solve(matrix, labels)
    variance = signal - np.sum(cross * np.linalg.solve(matrix, cross.T).T, axis=1)
    return mean, np.maximum(variance, 0)


def mismatch_values(points: np.ndarray, domain: list[float], seed: int) -> np.ndarray:
    child = np.random.SeedSequence(seed).spawn(5)[0]
    rng = np.random.default_rng(int(child.generate_state(1, dtype=np.uint64)[0]))
    extent = np.asarray(domain)
    centers = rng.uniform(0.12, 0.88, size=(6, 2)) * extent
    widths = rng.uniform(0.09, 0.22, size=(6, 2)) * extent
    radial = np.exp(-0.5 * np.sum(((points[:, None, :] - centers) / widths) ** 2, axis=2))
    bumps = radial @ np.array([1.3, -1.1, 0.8, -0.9, 1.0, -0.7])
    return bumps + 0.25 * np.sin(2 * np.pi * points[:, 0] / extent[0]) * np.cos(
        2 * np.pi * points[:, 1] / extent[1]
    )


def audit_world(
    audit: Audit,
    world_dir: Path,
    episodes: dict[str, Any],
    geometry: dict[str, Any],
    protocol: dict[str, Any],
) -> None:
    metrics = read_json(world_dir / "metrics.json")
    observations = read_json(world_dir / "observations.json")
    replay = read_json(world_dir / "replay_protocol.json")
    for file in world_dir.iterdir():
        if file.is_file():
            audit.source(file)
    with np.load(world_dir / "field.npz", allow_pickle=False) as saved:
        coordinates, values = saved["coordinates"], saved["latent_values"]
        metadata = json.loads(str(saved["metadata_json"]))
    lookup = {tuple(point): value for point, value in zip(coordinates, values, strict=True)}
    audit.check(
        len(lookup) == len(coordinates) <= 4096, "unique_bounded_world_union", geometry["id"]
    )
    audit.check(
        hashlib.sha256(coordinates.tobytes()).hexdigest() == metadata["coordinate_sha256"],
        "world_coordinate_hash",
        geometry["id"],
    )
    audit.check(
        metadata["physical_latent_jitter"] == 0, "no_latent_physical_jitter", geometry["id"]
    )
    audit.check(
        metrics["field_seed"] == geometry["field_seed"]
        and metrics["noise_seed"] == geometry["noise_seed"],
        "world_seed_manifest",
        geometry["id"],
    )
    audit.check(
        set(metrics["episodes"]) == set(episodes) == set(observations),
        "world_complete_arm_coverage",
        geometry["id"],
    )
    ordered = sorted(
        episodes.values(), key=lambda ep: metrics["episodes"][ep["id"]]["array_episode_index"]
    )
    input_hash = hashlib.sha256(
        json.dumps(ordered, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    audit.check(
        input_hash == metrics["input_episode_sha256"] == replay["input_episode_sha256"],
        "world_input_episode_hash",
        geometry["id"],
    )
    with np.load(world_dir / "evaluation_arrays.npz", allow_pickle=False) as arrays:
        for episode in ordered:
            ident = episode["id"]
            config = episode["config"]["mapping"]
            row_metrics = metrics["episodes"][ident]
            observation_rows = observations[ident]
            audit.check(
                len(observation_rows) == len(episode["receipts"]), "own_receipt_count", ident
            )
            points, labels, mismatch_labels = [], [], []
            for receipt, logged in zip(episode["receipts"], observation_rows, strict=True):
                tick, point = receipt["tick"], receipt["position"]
                audit.check(
                    logged["tick"] == tick
                    and logged["position"] == point
                    and logged["received"] == receipt["received"],
                    "own_receipt_membership",
                    ident,
                )
                audit.check(
                    logged["noise_key"] == [geometry["noise_seed"], tick, 0],
                    "original_tick_noise_key",
                    ident,
                )
                sequence = np.random.SeedSequence([geometry["noise_seed"], 0x4D47504E, tick, 0])
                innovation = float(np.random.default_rng(sequence).normal(0, config["noise_std"]))
                truth = float(lookup[tuple(point)])
                mismatch = float(
                    mismatch_values(np.array([point]), config["domain"], geometry["field_seed"])[0]
                )
                audit.numeric(logged["noise"], innovation, "indexed_noise_value", ident)
                audit.numeric(logged["matched_latent"], truth, "shared_registered_latent", ident)
                audit.numeric(
                    logged["matched_measurement"], truth + innovation, "matched_measurement", ident
                )
                audit.numeric(
                    logged["mismatch_measurement"],
                    mismatch + innovation,
                    "mismatch_measurement",
                    ident,
                )
                if receipt["received"]:
                    points.append(point)
                    labels.append(truth + innovation)
                    mismatch_labels.append(mismatch + innovation)
            train = np.asarray(points, dtype=float).reshape(-1, 2)
            ordinal = row_metrics["array_episode_index"]
            for name, shape in {
                "primary": protocol["grid_shape"],
                "dense20x14": [20, 14],
                "dense40x28": [40, 28],
            }.items():
                query = arrays[f"grid_{name}"]
                nx, ny = shape
                expected_grid = np.array(
                    [
                        [(x + 0.5) * config["domain"][0] / nx, (y + 0.5) * config["domain"][1] / ny]
                        for y in range(ny)
                        for x in range(nx)
                    ]
                )
                audit.numeric(query, expected_grid, "fixed_cell_center_grid", ident + name)
                mean, variance = direct_posterior(train, np.asarray(labels), query, config)
                mismatch_mean, _ = direct_posterior(
                    train, np.asarray(mismatch_labels), query, config
                )
                truth = np.array([lookup[tuple(point)] for point in query])
                mismatch = mismatch_values(query, config["domain"], geometry["field_seed"])
                audit.numeric(
                    arrays[f"matched_truth_{name}"], truth, "grid_shared_latent", ident + name
                )
                audit.numeric(
                    arrays[f"mismatch_truth_{name}"], mismatch, "grid_mismatch_truth", ident + name
                )
                audit.numeric(
                    arrays[f"episode_{ordinal}_{name}_matched_mean"],
                    mean,
                    "direct_own_posterior_mean",
                    ident + name,
                )
                audit.numeric(
                    arrays[f"episode_{ordinal}_{name}_mismatch_mean"],
                    mismatch_mean,
                    "direct_own_mismatch_mean",
                    ident + name,
                )
                audit.numeric(
                    arrays[f"episode_{ordinal}_{name}_latent_variance"],
                    variance,
                    "direct_own_posterior_variance",
                    ident + name,
                )
                expected = {
                    "mean_variance": float(np.mean(variance)),
                    "max_variance": float(np.max(variance)),
                    "matched_mse": float(np.mean((mean - truth) ** 2)),
                    "matched_rmse": float(np.sqrt(np.mean((mean - truth) ** 2))),
                    "mismatch_mse": float(np.mean((mismatch_mean - mismatch) ** 2)),
                    "mismatch_rmse": float(np.sqrt(np.mean((mismatch_mean - mismatch) ** 2))),
                }
                for key, value in expected.items():
                    audit.numeric(
                        row_metrics["grids"][name][key], value, "direct_" + key, ident + name
                    )
                    if name == "primary":
                        audit.numeric(row_metrics[key], value, "primary_alias_" + key, ident)
                if name == "primary":
                    audit.numeric(
                        episode["terminal_variance"],
                        expected["mean_variance"],
                        "online_terminal_variance_reconstruction",
                        ident,
                    )
                for threshold in protocol["threshold_sensitivity"]:
                    audit.check(
                        row_metrics["grids"][name]["threshold_success"][f"{threshold:.2f}"]
                        == (expected["mean_variance"] <= threshold),
                        "fixed_threshold_classification",
                        ident + name,
                    )


def audit_batch(audit: Audit, batch: Path) -> dict[str, Any]:
    protocol, manifest = read_json(batch / "protocol.json"), read_json(batch / "manifest.json")
    protocol_hash = sha256(batch / "protocol.json")
    for name in ("protocol.json", "manifest.json", "source_snapshot.zip"):
        audit.source(batch / name)
    audit.check(protocol_hash == manifest["protocol_sha256"], "protocol_hash", str(batch))
    audit.check(
        manifest["source_hashes"] == protocol["source_hashes"], "frozen_source_manifest", str(batch)
    )
    audit.check(
        bool(manifest.get("finished_utc")) and manifest.get("source_unchanged") is True,
        "finished_unchanged_batch",
        str(batch),
    )
    audit.check(not manifest["failures"], "no_failed_or_excluded_runs", str(batch))
    with zipfile.ZipFile(batch / "source_snapshot.zip") as archive:
        for name, digest in protocol["source_hashes"].items():
            audit.check(
                hashlib.sha256(archive.read(name)).hexdigest() == digest,
                "snapshot_source_hash",
                name,
            )
    methods = (
        ["adaptive", "cheap", "reuse"]
        if protocol["split"] in ("confirmation", "smoke")
        else ["adaptive"]
    )
    expected: dict[str, tuple[dict[str, Any], str, str]] = {
        f"{geometry['id']}-{condition}-{method}": (geometry, condition, method)
        for geometry in protocol["geometries"]
        for condition in protocol["conditions"]
        for method in methods
    }
    files = {path.stem: path for path in (batch / "episodes").glob("*.json")}
    audit.check(
        set(files) == set(expected) == set(manifest["completed"]),
        "complete_prespecified_episode_coverage",
        str(batch),
    )
    audit.check(
        len(manifest["completed"]) == len(set(manifest["completed"])),
        "unique_manifest_episode_ids",
        str(batch),
    )
    groups: dict[str, dict[str, Any]] = {geometry["id"]: {} for geometry in protocol["geometries"]}
    for ident, (geometry, condition, method) in expected.items():
        episode = read_json(files[ident])
        audit.source(files[ident])
        relative = files[ident].relative_to(batch).as_posix()
        audit.check(
            sha256(files[ident]) == manifest["raw_hashes"][relative], "episode_raw_hash", ident
        )
        audit.check(
            episode["id"] == ident
            and episode["geometry"] == geometry["id"]
            and episode["condition"] == condition
            and episode["method"] == method,
            "episode_identity",
            ident,
        )
        audit.check(episode["protocol_sha256"] == protocol_hash, "episode_protocol_binding", ident)
        config = episode["config"]["mapping"]
        expected_config = {
            "robot_count": 1,
            "model": "usv_curvature",
            "gp_backend": "exact",
            "domain": geometry["domain"],
            "seed": geometry["disturbance_seed"],
            "duration_s": protocol["duration_s"],
            "dt": protocol["dt"],
            "sample_period_s": protocol["sample_period_s"],
            "grid_shape": protocol["grid_shape"],
            "drift_strength": protocol["conditions"][condition][0],
            "dropout_prob": protocol["conditions"][condition][1],
        }
        audit.check(
            all(config[key] == value for key, value in expected_config.items()),
            "episode_frozen_mapping_config",
            ident,
        )
        expected_service = {
            key: protocol[key]
            for key in ("request_period_s", "release_delay_s", "shock_probability")
        }
        expected_service["work_budget_s"] = protocol["primary_budget_s"]
        audit.check(
            all(episode["config"][key] == value for key, value in expected_service.items()),
            "episode_frozen_service_config",
            ident,
        )
        audit_episode(audit, episode, protocol)
        groups[geometry["id"]][ident] = episode
    field_count = 0
    for geometry in protocol["geometries"]:
        world = batch / "worlds" / geometry["id"]
        if world.exists():
            audit_world(audit, world, groups[geometry["id"]], geometry, protocol)
            field_count += 1
        elif protocol["split"] == "confirmation":
            audit.check(False, "confirmation_world_present", geometry["id"])
    return {
        "path": str(batch.resolve()),
        "split": protocol["split"],
        "episodes": len(expected),
        "geometries": len(protocol["geometries"]),
        "worlds": field_count,
        "protocol_sha256": protocol_hash,
        "geometries_manifest": protocol["geometries"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("audit output exists; choose a new evidence filename")
    started = time.perf_counter()
    audit, batches = Audit(), []
    for batch in args.batches:
        try:
            batches.append(audit_batch(audit, batch))
        except Exception:
            audit.failures.append(
                {
                    "category": "unreadable_or_incomplete_batch",
                    "context": str(batch),
                    "traceback": traceback.format_exc(),
                }
            )
    for first_index, first in enumerate(batches):
        for second in batches[first_index + 1 :]:
            if first["split"] == second["split"]:
                continue  # Explicit version comparisons can intentionally reuse one split.
            for role in ("geometry_seed", "disturbance_seed", "field_seed", "noise_seed"):
                a = {row[role] for row in first["geometries_manifest"]}
                b = {row[role] for row in second["geometries_manifest"]}
                audit.check(
                    not a.intersection(b),
                    "fresh_split_" + role,
                    first["split"] + " versus " + second["split"],
                )
    result = {
        "schema": "independent-pilot-evidence-audit-v1",
        "status": "pass" if not audit.failures else "fail",
        "created_utc": datetime.now(UTC).isoformat(),
        "batches": batches,
        "checks": dict(audit.counts),
        "maxima": audit.maxima,
        "failures": audit.failures,
        "input_sha256": audit.inputs,
        "audit_script_sha256": sha256(Path(__file__)),
        "elapsed_seconds": time.perf_counter() - started,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "blas_threads": 1,
        },
        "scope": (
            "saved data integrity, causal event records, exact arc constraints, "
            "own-data direct GP reconstruction; no planner rerun and no empirical theorem"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "check_count": sum(audit.counts.values()),
                "failure_count": len(audit.failures),
                "first_failures": audit.failures[:20],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    if audit.failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
