"""Develop, freeze and execute the source-pool native benchmark study.

Every output directory is new. Development uses only ordinary methods to set the
target. The frozen runner refuses source drift and retains each failed execution.
Run commands and the final analysis contract are stored in the protocol itself.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import traceback
import zipfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings  # noqa: E402
from attain_sampling.sim.benchmark_profile import benchmark_field  # noqa: E402
from attain_sampling.sim.benchmark_recovery import (  # noqa: E402
    BenchmarkMissionSettings,
    BenchmarkRecoveryMission,
)

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("fixed_route", "monitor_only", "native_adaptive", "native_recovery", "native_always")
SCENARIOS = {"nominal": [], "early_hold": list(range(41, 61)), "late_hold": list(range(101, 141))}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_hashes() -> dict[str, str]:
    return {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in sorted(
            [*ROOT.glob("src/**/*.py"), Path(__file__), ROOT / "uv.lock", ROOT / "pyproject.toml"]
        )
    }


def frozen_source_hashes() -> dict[str, str]:
    extra = (
        "scripts/verify_final_benchmark.py",
        "scripts/analyze_final_benchmark.py",
        "ros/run_ros_recovery.ps1",
        "ros/ros_recovery.py",
    )
    return {**source_hashes(), **{name: digest(ROOT / name) for name in extra}}


def make_profile(index: int, *, fresh: bool, horizon: int, target: float = 0.0) -> dict[str, Any]:
    """One predeclared geometry distribution, balanced travel direction.

    Fresh randomness is a disjoint seed namespace, not rejection-selected starts.
    The two lane intervals enforce initial separation without outcome filtering.
    """
    seed = (230900 if fresh else 230100) + index
    rng = np.random.default_rng(seed)
    reverse = index % 2 == 1
    x = float(rng.uniform(2.30, 2.50) if reverse else rng.uniform(-1.0, -0.8))
    positions = [[x, float(rng.uniform(0.61, 0.75))], [x, float(rng.uniform(1.35, 1.49))]]
    headings = (rng.uniform(-0.10, 0.10, 2) + (np.pi if reverse else 0.0)).tolist()
    paths = [[xy, [xy[0] + (-4.5 if reverse else 4.5), xy[1]]] for xy in positions]
    xx, yy = np.meshgrid(np.linspace(-1.5, 3.0, 23), np.linspace(0.2, 1.9, 9))
    return {
        "schema_version": 1,
        "case_id": f"{'h' if fresh else 'd'}{index:02d}",
        "gate": {
            "bounds": [-1.32, 2.82, 0.38, 1.72],
            "min_separation": 0.4,
            "dt": 0.1,
            "r_min": 0.2,
            "max_speed": 0.26,
        },
        "pool_bounds": [-1.5, 3.0, 0.2, 1.9],
        "deadline_ticks": 200,
        "sensing_ticks": 20,
        "target": target,
        "length_scale": 0.5,
        "signal_variance": 1.0,
        "noise_variance": 0.0225,
        "planning_budget_s": 1.9,
        "added_latency_s": 0.0,
        "adaptive_lookahead_epochs": horizon,
        "minimum_improvement": 1e-6,
        "seed": seed + 10000,
        "query": np.column_stack((xx.ravel(), yy.ravel())).tolist(),
        "initial_positions": positions,
        "initial_headings": headings,
        "initial_paths": paths,
        "motion_holds": [],
        "field": {
            "offset": [-1.5, 0.2],
            "components": [
                [0.8, 1.2, 0.3, float(rng.uniform(-np.pi, np.pi))],
                [0.6, -0.4, 2.4, float(rng.uniform(-np.pi, np.pi))],
                [0.25, 2.8, -1.6, float(rng.uniform(-np.pi, np.pi))],
            ],
        },
    }


def run_one(profile: dict[str, Any], method: str, fixed_delay: float | None) -> dict[str, Any]:
    keys = (
        "deadline_ticks",
        "sensing_ticks",
        "target",
        "length_scale",
        "signal_variance",
        "noise_variance",
        "planning_budget_s",
        "added_latency_s",
        "seed",
        "adaptive_lookahead_epochs",
        "minimum_improvement",
    )
    settings = BenchmarkMissionSettings(
        method=method,
        gate=BenchmarkGateSettings(**profile["gate"]),
        fixed_delay_s=fixed_delay,
        **{k: profile[k] for k in keys},
    )
    mission = None
    try:
        mission = BenchmarkRecoveryMission(
            settings,
            positions=np.asarray(profile["initial_positions"]),
            headings=np.asarray(profile["initial_headings"]),
            paths=np.asarray(profile["initial_paths"]),
            query=np.asarray(profile["query"]),
            field_values=lambda xy: benchmark_field(xy, profile["field"]),
            motion_holds=frozenset(profile["motion_holds"]),
        )
        return {**mission.finish(), "profile": profile}
    except Exception:
        failure = traceback.format_exc()
        if mission is not None:
            try:
                return {**mission.failure_record(failure), "profile": profile}
            except Exception:
                failure += "\nFailure-prefix recording also failed:\n" + traceback.format_exc()
        return {
            "status": "failed",
            "failure": failure,
            "profile": profile,
            "settings": asdict(settings),
            "summary": {"target_met": False},
            "last_state": None,
        }


def save_execution(
    out: Path, name: str, profile: dict[str, Any], method: str, fixed_delay: float | None
) -> dict[str, Any]:
    start = perf_counter()
    raw = run_one(profile, method, fixed_delay)
    path = out / "raw" / f"{name}.json.gz"
    with gzip.open(path, "xt", encoding="utf-8") as stream:
        json.dump(raw, stream, allow_nan=False)
    entry = {
        "id": name,
        "case_id": profile["case_id"],
        "method": method,
        "raw": path.relative_to(out).as_posix(),
        "sha256": digest(path),
        "status": raw["status"],
        "summary": raw["summary"],
        "execution_wall_s": perf_counter() - start,
    }
    print(json.dumps(entry), flush=True)
    return entry


def develop(out: Path, horizon: int, cases: int) -> None:
    if cases < 1:
        raise ValueError("Development case count must be positive")
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    contract = {
        "stage": "ordinary-only target calibration",
        "cases": cases,
        "horizon": horizon,
        "target_rule": "75th percentile of nominal adaptive terminal variance",
        "methods": ["fixed_route", "native_adaptive"],
        "timing": "measured",
        "source_hashes": source_hashes(),
        "started_at": datetime.now(UTC).isoformat(),
    }
    write_once(out / "contract.json", contract)
    rows = []
    for i in range(cases):
        for method in contract["methods"]:
            p = make_profile(i, fresh=False, horizon=horizon)
            rows.append(save_execution(out, f"{p['case_id']}--{method}", p, method, None))
    write_once(out / "results.json", rows)
    if any(r["status"] != "completed" for r in rows):
        raise RuntimeError("Calibration incomplete; preserve failures and diagnose before freeze")
    values = [r["summary"]["mean_variance"] for r in rows if r["method"] == "native_adaptive"]
    target = float(np.quantile(values, 0.75, method="linear"))
    write_once(
        out / "calibration.json",
        {
            "target": target,
            "rule": contract["target_rule"],
            "horizon": horizon,
            "values": values,
            "results_sha256": digest(out / "results.json"),
            "source_unchanged": source_hashes() == contract["source_hashes"],
            "nominal_successes_at_target": sum(v <= target for v in values),
            "cases": cases,
        },
    )


def freeze(out: Path, development: Path, cases: int, diagnostic_cases: int) -> None:
    if cases < 16 or not 0 < diagnostic_cases <= cases:
        raise ValueError("Require at least16 geometries and a nonempty diagnostic subset")
    calibration = json.loads((development / "calibration.json").read_text())
    development_contract = json.loads((development / "contract.json").read_text())
    if development_contract["source_hashes"] != source_hashes():
        raise ValueError("Scientific source changed since calibration; do not freeze stale targets")
    if not calibration["source_unchanged"] or calibration["cases"] < 12:
        raise ValueError("Need at least12 complete stable-source calibration cases")
    if calibration["results_sha256"] != digest(development / "results.json"):
        raise ValueError("Calibration results changed")
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema_version": 1,
        "status": "frozen",
        "frozen_at": datetime.now(UTC).isoformat(),
        "scope": "Prospective native kinematic pool comparison; separate from live ROS checks",
        "target": calibration["target"],
        "target_rule": calibration["rule"],
        "calibration_path": development.relative_to(ROOT).as_posix(),
        "calibration_sha256": digest(development / "calibration.json"),
        "source_hashes": frozen_source_hashes(),
        "methods": list(METHODS),
        "scenarios": SCENARIOS,
        "profiles": [
            make_profile(
                i, fresh=True, horizon=calibration["horizon"], target=calibration["target"]
            )
            for i in range(cases)
        ],
        "schedules": [
            {"name": "measured", "fixed_delay_s": None, "case_count": cases},
            {"name": "fixed_0.1", "fixed_delay_s": 0.1, "case_count": diagnostic_cases},
        ],
        "primary": {
            "method": "native_recovery",
            "comparator": "native_adaptive",
            "schedule": "measured",
            "scenarios": ["early_hold", "late_hold"],
            "metric": "target_met",
            "minimum_effect": 0.10,
            "lower_95_interval_must_exceed": 0.0,
        },
        "bootstrap": {
            "cluster": "geometry; all methods/scenarios/schedules remain paired",
            "replicates": 10000,
            "seed": 239999,
            "confidence": 0.95,
        },
        "integrity": (
            "All executions retained; failures count as target misses; no resource violations"
        ),
        "secondaries": [
            "nominal success",
            "gained/lost successes",
            "mean/max GP variance",
            "actual map RMSE",
            "runtime and expiry",
            "fixed_route comparison",
            "always-on deadline search ablation",
            "fixed delay sensitivity",
            "dense evaluation grid sensitivity",
        ],
        "warnings": "Score only monitor_only nonintervening stream versus its own outcome; "
        "initial and emerging warnings separated; delivery time determines lead. "
        "Forecast concerns static routes, not ordinary adaptive continuation.",
        "multiplicity": "One primary contrast; secondary comparisons descriptive and unadjusted.",
        "completion_rule": "Report whether empirical gate passes; do not retune a failed result.",
        "limits": [
            "Two ideal kinematic robots; no hydrodynamics or hardware guarantee",
            "Fixed ExactGP and synthetic fields; variance is not map error",
            "Native recovery forecasts static routes, not holonomic adaptive-tail transfer",
            "Measured desktop timing depends on background load",
            "No measurement loss in this motion study; earlier negative loss result preserved",
        ],
    }
    write_once(out / "protocol.json", protocol)
    (out / "protocol.sha256").write_text(digest(out / "protocol.json") + "\n")
    with zipfile.ZipFile(out / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for name in protocol["source_hashes"]:
            archive.write(ROOT / name, name)
    print(
        json.dumps(
            {
                "protocol": str(out / "protocol.json"),
                "target": protocol["target"],
                "planned": (cases + diagnostic_cases) * len(SCENARIOS) * len(METHODS),
            }
        )
    )


def execute(protocol_path: Path, out: Path) -> None:
    protocol = json.loads(protocol_path.read_text())
    if digest(protocol_path) != protocol_path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Protocol hash mismatch")
    if frozen_source_hashes() != protocol["source_hashes"]:
        raise ValueError("Source differs from freeze; do not execute or relabel evidence")
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    write_once(
        out / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "protocol_sha256": digest(protocol_path),
            "started_at": datetime.now(UTC).isoformat(),
            "run_order_seed": 230923,
        },
    )
    jobs = []
    for schedule in protocol["schedules"]:
        for p in protocol["profiles"][: schedule["case_count"]]:
            for scenario, holds in protocol["scenarios"].items():
                for method in protocol["methods"]:
                    jobs.append((schedule, p, scenario, holds, method))
    order = np.random.default_rng(230923).permutation(len(jobs))
    rows = []
    for index in order:
        schedule, p, scenario, holds, method = jobs[index]
        profile = {**p, "motion_holds": holds}
        name = f"{schedule['name']}--{p['case_id']}--{scenario}--{method}"
        row = save_execution(out, name, profile, method, schedule["fixed_delay_s"])
        rows.append({**row, "scenario": scenario, "schedule": schedule["name"]})
        with (out / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rows[-1], allow_nan=False) + "\n")
    write_once(
        out / "results.json",
        {
            "protocol_sha256": digest(protocol_path),
            "rows": rows,
            "source_unchanged": frozen_source_hashes() == protocol["source_hashes"],
            "completed_at": datetime.now(UTC).isoformat(),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("develop")
    dev.add_argument("--out", type=Path, required=True)
    dev.add_argument("--horizon", type=int, choices=[1, 2, 3], required=True)
    dev.add_argument("--cases", type=int, default=16)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--out", type=Path, required=True)
    frozen.add_argument("--development", type=Path, required=True)
    frozen.add_argument("--cases", type=int, default=32)
    frozen.add_argument("--diagnostic-cases", type=int, default=8)
    run = sub.add_parser("run")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "develop":
        develop(args.out.resolve(), args.horizon, args.cases)
    elif args.command == "freeze":
        freeze(args.out.resolve(), args.development.resolve(), args.cases, args.diagnostic_cases)
    else:
        execute(args.protocol.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
