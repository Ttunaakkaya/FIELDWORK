"""Paired comparison orchestration and the public local-demo entry points.

Evidence validation and immutable artifact persistence have their own private
modules; callers keep using the functions exported here.
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from attain_sampling.demo._artifacts import (
    _auditable_summary,
    _write_json,
)
from attain_sampling.demo._artifacts import latest_comparison as latest_comparison
from attain_sampling.demo._artifacts import save_comparison as save_comparison
from attain_sampling.demo._validation import _validate_methods, _validate_pairing, _validate_plans
from attain_sampling.eval.artifacts import canonical_digest
from attain_sampling.sim.mapping import AVAILABLE_METHODS as AVAILABLE_METHODS
from attain_sampling.sim.mapping import (
    METHODS,
    MappingConfig,
    run_mapping,
)

SCENARIOS = {
    "nominal": {"dropout_prob": 0.0, "drift_strength": 0.0},
    "dropout": {"dropout_prob": 0.30, "drift_strength": 0.0},
    "drift": {"dropout_prob": 0.0, "drift_strength": 0.35},
    "combined": {"dropout_prob": 0.30, "drift_strength": 0.35},
}


def scenario_config(
    scenario: str = "combined",
    *,
    robots: int = 3,
    seed: int = 7,
    duration_s: float = 90.0,
    model: str = "holonomic",
    gp_backend: str = "exact",
    sogp_max_basis: int = 64,
    sogp_novelty_tolerance: float = 1e-6,
    controller: str = "filter",
    qp_alpha: float = 1.0,
    qp_polygon_sides: int = 16,
    qp_max_iter: int = 10000,
    qp_acceptance_tol: float = 1e-7,
    dp_horizon_steps: int = 4,
    dp_grid_shape: tuple[int, int] = (9, 7),
    dp_travel_weight: float = 0.01,
    p_controller_rollout: bool = True,
    p_retain_plan: bool = True,
    p_event_triggers: bool = True,
    p_deviation_trigger_m: float = 1.5,
    p_intervention_trigger_mps: float = 0.25,
    p_switch_margin: float = 0.01,
    p_max_rollout_candidates: int = 6,
    target_mean_variance: float | None = None,
) -> MappingConfig:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    return MappingConfig(
        robot_count=robots,
        seed=seed,
        duration_s=duration_s,
        model=model,
        gp_backend=gp_backend,
        sogp_max_basis=sogp_max_basis,
        sogp_novelty_tolerance=sogp_novelty_tolerance,
        controller=controller,
        qp_alpha=qp_alpha,
        qp_polygon_sides=qp_polygon_sides,
        qp_max_iter=qp_max_iter,
        qp_acceptance_tol=qp_acceptance_tol,
        dp_horizon_steps=dp_horizon_steps,
        dp_grid_shape=dp_grid_shape,
        dp_travel_weight=dp_travel_weight,
        p_controller_rollout=p_controller_rollout,
        p_retain_plan=p_retain_plan,
        p_event_triggers=p_event_triggers,
        p_deviation_trigger_m=p_deviation_trigger_m,
        p_intervention_trigger_mps=p_intervention_trigger_mps,
        p_switch_margin=p_switch_margin,
        p_max_rollout_candidates=p_max_rollout_candidates,
        target_mean_variance=target_mean_variance,
        dropout_prob=SCENARIOS[scenario]["dropout_prob"],
        drift_strength=SCENARIOS[scenario]["drift_strength"],
    )


def run_comparison(
    config: MappingConfig, *, scenario: str = "custom", methods: tuple[str, ...] = METHODS
) -> dict[str, Any]:
    """Change only policy, retaining failed missions with valid paired prefixes."""
    started = time.perf_counter()
    _validate_methods(config, methods)
    runs = [run_mapping(config, method) for method in methods]
    _validate_pairing(config, runs)
    for run in runs:
        _validate_plans(config, run)
    failure_count = sum(run.get("status") == "failed" for run in runs)
    return {
        "schema_version": 1,
        "status": "completed_with_failures" if failure_count else "completed",
        "failure_count": failure_count,
        "mode": "independent_sogp" if config.gp_backend == "sogp" else "independent_exact_gp",
        "scenario": scenario,
        "config": asdict(config),
        "config_hash": canonical_digest(asdict(config)),
        "created_at": datetime.now(UTC).isoformat(),
        "runs": runs,
        "selected_methods": list(methods),
        "runtime_s": time.perf_counter() - started,
        "claims": {
            "ecc_reproduction": False,
            "formal_safety_certificate": False,
            "field_error_guarantee": False,
            "comparison_scope": "paired synthetic finite-grid kinematic simulation",
            "failed_runs": "retained as partial trajectories; not full-horizon performance scores",
            "dp_forecast": (
                "M2 geometric timed-sample forecast; not controller-in-the-loop rollout, "
                "remaining-budget reachability certification, or M4 attainability"
            ),
            "p_forecast": (
                "M4 nominal controller rollout plus an executable hold continuation over the "
                "remaining epochs; an upper candidate for the mission-end value, not an "
                "attainability floor, a recovery certificate or an impossibility proof"
            ),
        },
    }


def benchmark(
    base: MappingConfig,
    *,
    seeds: list[int],
    scenarios: list[str],
    output_root: Path,
    methods: tuple[str, ...] = METHODS,
) -> dict[str, Any]:
    """A pilot precedes the remaining jobs; summary includes every requested job."""
    if not seeds or not scenarios or len(set(seeds)) != len(seeds):
        raise ValueError("benchmark requires unique seeds and at least one scenario")
    _validate_methods(base, methods)
    records: list[dict[str, Any]] = []
    pilot_s: float | None = None
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario}")
        for seed in seeds:
            config = replace(
                base,
                seed=seed,
                dropout_prob=SCENARIOS[scenario]["dropout_prob"],
                drift_strength=SCENARIOS[scenario]["drift_strength"],
            )
            comparison = run_comparison(config, scenario=scenario, methods=methods)
            path = save_comparison(comparison, output_root)
            if pilot_s is None:
                pilot_s = float(comparison["runtime_s"])
                total = pilot_s * len(seeds) * len(scenarios)
                print(
                    f"Pilot comparison: {pilot_s:.2f}s; projected batch compute: {total:.1f}s "
                    "(excludes artifact I/O; linear estimate, not a guarantee).",
                    flush=True,
                )
            for run in comparison["runs"]:
                records.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "path": str(path),
                        "method": run["method"],
                        **_auditable_summary(run, config.duration_s),
                    }
                )
            print(
                f"Saved {scenario}, seed {seed}: {path.name} "
                f"({comparison['status']}; {comparison['failure_count']} failed missions)",
                flush=True,
            )
    failure_count = sum(row["status"] == "failed" for row in records)
    result = {
        "mode": "independent_development_benchmark",
        "status": "completed_with_failures" if failure_count else "completed",
        "failure_count": failure_count,
        "pilot_comparison_s": pilot_s,
        "seeds": seeds,
        "scenarios": scenarios,
        "selected_methods": list(methods),
        "records": records,
        "interpretation": (
            "Development scenarios; no held-out superiority claim. Failed missions are retained; "
            "their partial metrics must not be compared as completed full-horizon scores."
        ),
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = output_root / f"benchmark-{stamp}.json"
    _write_json(path, result)
    result["report_path"] = str(path)
    return result
