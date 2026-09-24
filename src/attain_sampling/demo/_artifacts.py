"""Serialize complete evidence bundles, including partial and failed missions.

A DONE marker certifies complete serialization and verified hashes, never mission
success. Historical schema-v1 records retain their original optional fields.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from attain_sampling.demo._validation import _validate_plans
from attain_sampling.eval.artifacts import canonical_digest
from attain_sampling.sim.mapping import MappingConfig

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _source_provenance() -> dict[str, Any]:
    hashes: dict[str, str] = {}
    for path in sorted(PACKAGE_ROOT.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".html", ".css", ".js"}:
            hashes["attain_sampling/" + path.relative_to(PACKAGE_ROOT).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    revision: str | None = None
    dirty: bool | None = None
    try:
        if not (PROJECT_ROOT / "src" / "attain_sampling").is_dir():
            raise OSError("installed wheel has no source checkout Git provenance")
        git = ["git", "-c", f"safe.directory={PROJECT_ROOT.as_posix()}"]
        head = subprocess.run(
            [*git, "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        revision = head.stdout.strip() if head.returncode == 0 else None
        status = subprocess.run(
            [*git, "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except OSError:
        pass
    return {"git_revision": revision, "git_dirty": dirty, "source_sha256": hashes}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _auditable_summary(run: dict[str, Any], duration_s: float) -> dict[str, Any]:
    """Keep metric keys compatible while labelling incomplete mission outcomes."""
    status = run.get("status", "completed")
    return {
        **run["summary"],
        "status": status,
        "failure": run.get("failure"),
        "requested_duration_s": duration_s,
        "metric_scope": (
            "partial_mission_at_last_executed_time"
            if status == "failed"
            else "completed_full_horizon"
        ),
    }


def save_comparison(comparison: dict[str, Any], output_root: Path) -> Path:
    """New directory per run; DONE denotes saved evidence, not mission success."""
    for run in comparison["runs"]:
        _validate_plans(MappingConfig(**comparison["config"]), run)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_name = f"{stamp}-{comparison['config_hash'][:8]}-{uuid.uuid4().hex[:6]}"
    destination = output_root.resolve() / run_name
    destination.mkdir(parents=True, exist_ok=False)
    _write_json(destination / "comparison.json", comparison)
    (destination / "config.yaml").write_text(
        yaml.safe_dump(comparison["config"], sort_keys=True), encoding="utf-8"
    )
    metadata = {
        **_source_provenance(),
        "created_at": comparison["created_at"],
        "config_hash": comparison["config_hash"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "command": sys.argv,
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "pyarrow", "matplotlib", "imageio", "osqp")
        },
        "comparison_status": comparison.get("status", "completed"),
        "failure_count": comparison.get("failure_count", 0),
        "done_marker_scope": "artifact serialization complete; inspect mission status separately",
        "controller_config": {
            key: value
            for key, value in comparison["config"].items()
            if key == "controller" or key.startswith("qp_")
        },
        "selected_methods": comparison.get(
            "selected_methods", [run["method"] for run in comparison["runs"]]
        ),
        "planner_config": {
            key: value
            for key, value in comparison["config"].items()
            if key.startswith("dp_") or key.startswith("p_") or key == "target_mean_variance"
        },
        "gp_config": {
            key: value
            for key, value in comparison["config"].items()
            if key == "gp_backend" or key.startswith("sogp_")
        },
        "gp_forecast_scopes": {
            run["method"]: run["scope"].get("forecast") for run in comparison["runs"]
        },
        "seed_manifest": comparison["runs"][0]["seed_manifest"],
        "claims": comparison["claims"],
    }
    _write_json(destination / "metadata.json", metadata)
    with zipfile.ZipFile(destination / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in metadata["source_sha256"]:
            path = PACKAGE_ROOT.parent / relative
            archive.write(path, relative)
        for name in ("pyproject.toml", "uv.lock"):
            path = PROJECT_ROOT / name
            if path.is_file():
                archive.write(path, name)
    _write_json(
        destination / "summary.json",
        {
            run["method"]: _auditable_summary(run, comparison["config"]["duration_s"])
            for run in comparison["runs"]
        },
    )
    for run in comparison["runs"]:
        method_dir = destination / run["method"]
        method_dir.mkdir()
        pq.write_table(pa.Table.from_pylist(run["motion"]), method_dir / "robots.parquet")
        pq.write_table(pa.Table.from_pylist(run["samples"]), method_dir / "samples.parquet")
        controls = run.get("controls", [])
        plans = run.get("plans", [])
        _write_json(method_dir / "plans.json", plans)
        _write_json(method_dir / "plan_events.json", run.get("plan_events", []))
        _write_json(method_dir / "gp_updates.json", run.get("gp_updates", []))
        _write_json(method_dir / "gp_failures.json", run.get("gp_failures", []))
        _write_json(
            method_dir / "gp_telemetry.json",
            {
                "final": run.get("gp_telemetry"),
                "frames": [
                    {"time_s": frame["time_s"], **frame["gp_telemetry"]}
                    for frame in run["frames"]
                    if "gp_telemetry" in frame
                ],
            },
        )
        planned_samples = [
            {"plan_id": plan["plan_id"], "time_s": time_s, "robot_id": robot, "position": position}
            for plan in plans
            for time_s, epoch in zip(plan["sample_times_s"], plan["targets_by_epoch"], strict=True)
            for robot, position in enumerate(epoch)
        ]
        planned_schema = pa.schema(
            [
                ("plan_id", pa.string()),
                ("time_s", pa.float64()),
                ("robot_id", pa.int64()),
                ("position", pa.list_(pa.float64(), 2)),
            ]
        )
        pq.write_table(
            pa.Table.from_pylist(planned_samples, schema=planned_schema),
            method_dir / "planned_samples.parquet",
        )
        _write_json(method_dir / "controls.json", controls)
        # Include the union of keys: failure diagnostics can extend a successful
        # event's schema, and Arrow otherwise takes column names from row zero.
        control_keys = sorted({key for event in controls for key in event})
        control_rows = [{key: event.get(key) for key in control_keys} for event in controls]
        pq.write_table(pa.Table.from_pylist(control_rows), method_dir / "controls.parquet")
        _write_json(
            method_dir / "status.json",
            {"status": run.get("status", "completed"), "failure": run.get("failure")},
        )
        metrics = [
            {key: value for key, value in frame.items() if isinstance(value, (int, float))}
            for frame in run["frames"]
        ]
        pq.write_table(pa.Table.from_pylist(metrics), method_dir / "timeseries.parquet")
        _write_json(method_dir / "seed_manifest.json", run["seed_manifest"])
    artifacts = {
        p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(destination.rglob("*"))
        if p.is_file()
    }
    _write_json(destination / "artifact_manifest.json", artifacts)
    # A read-back catches truncation or an invalid/nonfinite serialized result.
    loaded = json.loads((destination / "comparison.json").read_text(encoding="utf-8"))
    if loaded["config_hash"] != canonical_digest(loaded["config"]):
        raise RuntimeError("serialized configuration hash mismatch")
    for relative, expected_hash in artifacts.items():
        if hashlib.sha256((destination / relative).read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError(f"serialized artifact hash mismatch: {relative}")
    (destination / "DONE").write_text(
        "artifact serialization complete; mission success is recorded in comparison.json\n",
        encoding="utf-8",
    )
    return destination


def latest_comparison(output_root: Path) -> Path | None:
    candidates = [
        path for path in output_root.glob("*/comparison.json") if (path.parent / "DONE").is_file()
    ]
    return max(candidates, key=lambda path: path.parent.name) if candidates else None
