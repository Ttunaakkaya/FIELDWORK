"""Run a frozen recovery protocol serially, retaining every failed or successful mission.

Usage: python scripts/run_recovery_study.py --protocol PATH --output NEW_DIRECTORY
The adjacent .sha256 file and frozen-source.json must match before execution.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402

from attain_sampling.sim.mapping import MappingConfig  # noqa: E402
from attain_sampling.sim.recovery import RecoveryMission, RecoverySettings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path: Path, data: Any) -> None:
    raw = (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def validate_protocol(protocol: dict[str, Any]) -> None:
    """Reject incomplete or ambiguous batches before starting any mission."""
    if type(protocol.get("schema_version")) is not int or protocol["schema_version"] != 1:
        raise ValueError("Unsupported recovery protocol schema")
    methods = protocol["methods"]
    allowed = {
        "B2",
        "geometry_rollout",
        "nominal_warning",
        "progress_warning",
        "monitor_only",
        "loss_joint",
        "loss_receipt",
    }
    if (
        not isinstance(methods, list)
        or not methods
        or any(method not in allowed for method in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("Recovery methods must be a nonempty unique supported list")
    ceiling = protocol["batch_ceiling_s"]
    if type(ceiling) not in (int, float) or not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Study ceiling must be finite and positive")
    for key in ("cases", "schedules"):
        rows = protocol[key]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Protocol {key} must be a nonempty list")
        ids = [row["id"] for row in rows]
        if any(
            not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name)
            for name in ids
        ) or len({name.lower() for name in ids}) != len(ids):
            raise ValueError(f"Protocol {key} IDs must be unique safe filename components")
    blocks = {case["block"] for case in protocol["cases"]}
    selected_blocks = set()
    for schedule in protocol["schedules"]:
        selection = schedule["blocks"]
        if (
            not isinstance(selection, list)
            or not selection
            or len(set(selection)) != len(selection)
            or not set(selection) <= blocks
        ):
            raise ValueError("Schedule blocks must name unique existing case blocks")
        selected_blocks.update(selection)
        for key in ("fixed_delay_s", "acceptance_budget_s"):
            value = schedule.get(key)
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
            ):
                raise ValueError("Schedule delays and budgets must be finite and nonnegative")
    if selected_blocks != blocks:
        raise ValueError("Every case block must appear in a schedule")
    names = [
        f"{schedule['id']}--{case['id']}--{method}".lower()
        for schedule in protocol["schedules"]
        for case in protocol["cases"]
        if case["block"] in schedule["blocks"]
        for method in methods
    ]
    if (
        type(protocol["planned_missions"]) is not int
        or len(names) != protocol["planned_missions"]
        or len(set(names)) != len(names)
    ):
        raise ValueError("Study size or unique mission names differ from the frozen protocol")
    for case in protocol["cases"]:
        raw = dict(protocol["config"], **case["config_overrides"])
        for name in ("domain", "grid_shape", "dp_grid_shape"):
            if name in raw:
                raw[name] = tuple(raw[name])
        MappingConfig(**raw)


def required_sources() -> set[str]:
    return {
        *(path.relative_to(ROOT).as_posix() for path in (ROOT / "src").rglob("*.py")),
        "scripts/run_recovery_study.py",
        "pyproject.toml",
    }


def validate_source_manifest(frozen: dict[str, str]) -> None:
    if not isinstance(frozen, dict) or not required_sources() <= frozen.keys():
        raise ValueError("Frozen source manifest must include package, runner and pyproject.toml")
    for name, source_hash in frozen.items():
        path = Path(name)
        if (
            path.is_absolute()
            or path.as_posix() != name
            or ".." in path.parts
            or not (ROOT / path).resolve().is_relative_to(ROOT)
            or not isinstance(source_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", source_hash) is None
        ):
            raise ValueError(f"Invalid frozen source entry: {name}")


def changed_sources(frozen: dict[str, str]) -> list[str]:
    changes = set(required_sources() - frozen.keys())
    for name, source_hash in frozen.items():
        try:
            if digest(ROOT / name) != source_hash:
                changes.add(name)
        except OSError:
            changes.add(name)
    return sorted(changes)


def run(protocol_path: Path, output: Path) -> None:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = protocol_path.with_suffix(".sha256").read_text().strip()
    if digest(protocol_path) != expected:
        raise ValueError("Frozen protocol hash mismatch")
    validate_protocol(protocol)
    manifest_path = protocol_path.parent / "frozen-source.json"
    manifest_hash = digest(manifest_path)
    frozen = json.loads(manifest_path.read_text())
    validate_source_manifest(frozen)
    if changes := changed_sources(frozen):
        raise ValueError(f"Frozen execution source changed: {changes}")
    output.mkdir(exist_ok=False, parents=True)
    (output / "raw").mkdir()
    data: dict[str, Any] = {
        "protocol": protocol,
        "protocol_sha256": expected,
        "frozen_source": frozen,
        "source_manifest_sha256": manifest_hash,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version,
            "numpy": np.__version__,
            "numeric_threads": 1,
            "numeric_thread_environment": {
                name: os.environ[name]
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "process_id": os.getpid(),
            "mission_concurrency": 1,
            "load": "serial execution; desktop background load uncontrolled",
        },
        "missions": [],
        "complete": False,
    }
    write_once(output / "started.json", data)
    started = perf_counter()
    try:
        for schedule in protocol["schedules"]:
            cases = [case for case in protocol["cases"] if case["block"] in schedule["blocks"]]
            for index, case in enumerate(cases):
                methods = protocol["methods"]
                rotation = index % len(methods)
                for method in methods[rotation:] + methods[:rotation]:
                    data["active_mission"] = {
                        "schedule": schedule["id"],
                        "case_id": case["id"],
                        "method": method,
                        "stage": "not_started",
                    }
                    if perf_counter() - started > protocol["batch_ceiling_s"]:
                        raise TimeoutError("Predeclared study ceiling reached")
                    raw = dict(protocol["config"], **case["config_overrides"])
                    for name in ("domain", "grid_shape", "dp_grid_shape"):
                        if name in raw:
                            raw[name] = tuple(raw[name])
                    config = MappingConfig(**raw)
                    settings = RecoverySettings(
                        method=method,
                        initial_positions=tuple(tuple(point) for point in case["starts"]),
                        disturbance_ticks=tuple(case["pulse_ticks"])
                        if "pulse_ticks" in case
                        else None,
                        fixed_delay_s=schedule.get("fixed_delay_s"),
                        acceptance_budget_s=schedule.get("acceptance_budget_s"),
                    )
                    data["active_mission"]["stage"] = "running"
                    result = RecoveryMission(config, settings).finish()
                    data["active_mission"]["stage"] = "saving"
                    name = f"{schedule['id']}--{case['id']}--{method}.json.gz"
                    write_once(output / "raw" / name, result)
                    success = (
                        result["status"] == "completed"
                        and result["summary"]["mean_variance"] <= config.target_mean_variance
                    )
                    data["missions"].append(
                        {
                            "schedule": schedule["id"],
                            "case_id": case["id"],
                            "method": method,
                            "block": case["block"],
                            "geometry_id": case["geometry_id"],
                            "success": success,
                            "status": result["status"],
                            "summary": result["summary"],
                            "raw_path": "raw/" + name,
                            "raw_sha256": digest(output / "raw" / name),
                        }
                    )
                    del data["active_mission"]
                    print(
                        f"{len(data['missions'])}/{protocol['planned_missions']} "
                        f"{schedule['id']} {case['id']} {method} success={success}",
                        flush=True,
                    )
            write_once(output / f"partial-{schedule['id']}.json.gz", data)
        if len(data["missions"]) != protocol["planned_missions"]:
            raise ValueError("Study size differs from the frozen protocol")
        data["complete"] = True
    except BaseException as error:
        data["execution_error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        changes = changed_sources(frozen)
        for path, expected_hash in (
            (protocol_path, expected),
            (manifest_path, manifest_hash),
        ):
            try:
                matches = digest(path) == expected_hash
            except OSError:
                matches = False
            if not matches:
                changes.append(str(path))
        data["source_verification"] = {
            "before": True,
            "after": not changes,
            "changed_files": changes,
        }
        drift_only = bool(changes) and "execution_error" not in data
        if changes:
            data["complete"] = False
            if drift_only:
                data["execution_error"] = f"ValueError: Frozen execution source changed: {changes}"
        data["elapsed_s"] = perf_counter() - started
        data["finished_at_utc"] = datetime.now(UTC).isoformat()
        write_once(output / "results.json", data)
        if drift_only:
            raise ValueError(f"Frozen execution source changed: {changes}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.protocol, args.output)


if __name__ == "__main__":
    main()
