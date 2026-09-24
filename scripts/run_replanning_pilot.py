"""Freeze and run the bounded one-USV study serially with resumable artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import zipfile
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path

# Before importing NumPy: one linear-algebra thread, serial measured planning.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402

from attain_sampling.sim.mapping_config import MappingConfig  # noqa: E402
from attain_sampling.sim.replanning_pilot import (  # noqa: E402
    PilotConfig,
    run_episode,
    save_json,
)

ROOT = Path(__file__).resolve().parents[1]


def source_files() -> list[Path]:
    return sorted(
        [p for p in (ROOT / "src").rglob("*.py")]
        + [p for p in (ROOT / "scripts").glob("*replanning*.py")]
        + [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    )


def hashes() -> dict[str, str]:
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files()
    }


def freeze(path: Path, split: str) -> None:
    if path.exists():
        raise FileExistsError("Frozen protocols are immutable; use a new name")
    counts = {"smoke": 1, "development": 8, "followup": 8, "confirmation": 12}
    bases = {"smoke": 30000, "development": 41000, "followup": 42000, "confirmation": 51000}
    base, n = bases[split], counts[split]
    geometries = []
    for i in range(n):
        rng = np.random.default_rng(base + i)
        geometries.append(
            {
                "id": f"{split}-{i:02d}",
                "geometry_seed": base + i,
                "domain": [float(rng.uniform(32, 52)), float(rng.uniform(25, 38))],
                "disturbance_seed": base + 1000 + i,
                "field_seed": base + 2000 + i,
                "noise_seed": base + 3000 + i,
            }
        )
    protocol = {
        "schema": "replanning-protocol-v1",
        "split": split,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "source_hashes": hashes(),
        "geometries": geometries,
        "conditions": {
            "nominal": [0, 0],
            "motion": [0.25, 0],
            "loss": [0, 0.25],
            "combined": [0.25, 0.25],
        },
        "duration_s": 30,
        "dt": 0.5,
        "sample_period_s": 5,
        "request_period_s": 10,
        "release_delay_s": 1.5,
        "budgets_s": [0.25, 0.75],
        "primary_budget_s": 0.75,
        "shock_probability": 0.15,
        "grid_shape": [10, 7],
        "primary_threshold": 0.55,
        "threshold_sensitivity": [0.5, 0.55, 0.6],
        "effect_threshold": 0.01,
        "precision_halfwidth": 0.005,
        "gate": "A=ordinary-greedy nominal terminal cost minus family oracle; "
        "M=strong cheap/rollout/reuse per-state envelope cost minus oracle at .75s. "
        "Mean decisions and four conditions within each geometry; t95 CI across geometries. "
        "Positive: both lower bounds>.01 and both halfwidths<=.005. "
        "Negative: either upper bound<.01 with its halfwidth<=.005. Else unresolved. "
        "One 8-geometry followup after unresolved development, then defer learner if unresolved.",
        "confirmation": "Fresh 12 geometries, same A/M contrasts and practical/precision criteria. "
        "No tuning or learner after negative/unresolved development gate. "
        "End-to-end adaptive/cheap/reuse at .75s are secondary.",
        "exclusion": "None. Preserve failures; a failure invalidates the gate pending repair/rerun "
        "in a new version, with superseded outputs retained.",
        "timing": "Serial one-thread BLAS; measured workers replayed with fixed release. "
        "Whole work units, conservative time-to-start estimate, no hard cap/preemption. "
        "Overrun consumes recorded time and leaves target unchanged; worker busy blocks requests. "
        "Final .5s admission interval commits incumbent motion with current observed innovation. "
        "No sensor event at release. Validation/copy must fit reserved interval.",
        "headroom_scope": "Nominal futures from observed adaptive histories; hidden future shocks. "
        "The best-of-three cheap envelope is privileged and not a deployed comparator. "
        "Six candidates: retain, adaptive greedy, four heading-relative turns.",
        "cost_rationale": "profile-final.json: adaptive .046s, 6-candidate exhaustive .773s; "
        ".25s exposes sparse evaluation, .75s approaches family cost; "
        "1.5s common service includes .5s admission. No action-lattice expansion.",
        "threshold_rationale": ".01 variance is 1% of unit prior variance and about 1.8% of "
        "the fixed .55 secondary target. Halfwidth .005 resolves half this effect.",
    }
    save_json(path, protocol)
    print(f"Frozen {split}: {path}", flush=True)


def execute(protocol_path: Path, out: Path, *, fields: bool) -> None:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if hashes() != protocol["source_hashes"]:
        raise RuntimeError(
            "Source changed since freeze; preserve protocol and freeze a new version"
        )
    out.mkdir(parents=True, exist_ok=True)
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["protocol_sha256"] != protocol_hash:
            raise ValueError("Resume protocol mismatch")
    else:
        manifest = {
            "protocol_sha256": protocol_hash,
            "protocol": str(protocol_path),
            "started_utc": datetime.now(UTC).isoformat(),
            "completed": [],
            "failures": [],
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "blas_threads": 1,
                "timing_workers": 1,
            },
            "source_hashes": hashes(),
        }
        save_json(out / "protocol.json", protocol)
        with zipfile.ZipFile(out / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as z:
            for p in source_files():
                z.write(p, p.relative_to(ROOT))
        requirements = "\n".join(
            sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
        )
        (out / "environment.txt").write_text(requirements, encoding="utf-8")
    started = time.perf_counter()
    for geo in protocol["geometries"]:
        episodes = []
        for condition, (drift, loss) in protocol["conditions"].items():
            c = MappingConfig(
                robot_count=1,
                model="usv_curvature",
                domain=tuple(geo["domain"]),
                duration_s=protocol["duration_s"],
                dt=protocol["dt"],
                sample_period_s=protocol["sample_period_s"],
                grid_shape=tuple(protocol["grid_shape"]),
                seed=geo["disturbance_seed"],
                drift_strength=drift,
                dropout_prob=loss,
            )
            cfg = PilotConfig(
                c,
                request_period_s=protocol["request_period_s"],
                release_delay_s=protocol["release_delay_s"],
                work_budget_s=protocol["primary_budget_s"],
                shock_probability=protocol["shock_probability"],
            )
            methods = (
                ["adaptive", "cheap", "reuse"]
                if protocol["split"] in ("confirmation", "smoke")
                else ["adaptive"]
            )
            for method in methods:
                ident = f"{geo['id']}-{condition}-{method}"
                path = out / "episodes" / f"{ident}.json"
                if path.exists():
                    ep = json.loads(path.read_text())
                    if ep["status"] != "completed":
                        raise RuntimeError(f"Preserved failed run requires a new batch: {ident}")
                else:
                    try:
                        ep = run_episode(
                            cfg,
                            method,
                            diagnostic=method == "adaptive",
                            diagnostic_budgets=tuple(protocol["budgets_s"]),
                        )
                        ep.update(
                            id=ident,
                            geometry=geo["id"],
                            condition=condition,
                            protocol_sha256=protocol_hash,
                        )
                    except Exception as error:
                        ep = {
                            "id": ident,
                            "status": "failed",
                            "error": str(error),
                            "traceback": traceback.format_exc(),
                            "geometry": geo["id"],
                            "condition": condition,
                        }
                        manifest["failures"].append(ident)
                        save_json(path, ep)
                        save_json(manifest_path, manifest)
                        raise
                    save_json(path, ep)
                episodes.append(ep)
                if ident not in manifest["completed"]:
                    manifest["completed"].append(ident)
                save_json(manifest_path, manifest)
                print(
                    f"{ident}: completed ({time.perf_counter() - started:.1f}s batch elapsed)",
                    flush=True,
                )
        if fields:
            from attain_sampling.eval.replanning_fields import evaluate_paired_episodes

            world_dir = out / "worlds" / geo["id"]
            if not (world_dir / "metrics.json").exists():
                evaluate_paired_episodes(episodes, world_dir, geo["field_seed"], geo["noise_seed"])
    manifest["finished_utc"] = datetime.now(UTC).isoformat()
    manifest["last_session_wall_s"] = time.perf_counter() - started
    manifest["source_unchanged"] = hashes() == protocol["source_hashes"]
    manifest["raw_hashes"] = {
        p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((out / "episodes").glob("*.json"))
    }
    save_json(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument(
        "--split", choices=["smoke", "development", "followup", "confirmation"], default="smoke"
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fields", action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.protocol, args.split)
    else:
        if args.output is None:
            parser.error("run requires --output")
        execute(args.protocol, args.output, fields=args.fields)


if __name__ == "__main__":
    main()
