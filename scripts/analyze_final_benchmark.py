"""Analyze the frozen native study with paired geometry-cluster inference.

Only independently audited outcomes enter numerical tables. All declared failed
missions remain target misses. A missing/corrupt record fails the integrity gate;
secondary methods, grids and timing schedules cannot replace the primary claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def descriptive(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "observed": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
            "p95": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "observed": len(values),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "p95": float(np.quantile(array, 0.95)),
    }


def paired_comparison(
    rows: list[dict[str, Any]], method: str, baseline: str, bootstrap: dict[str, Any]
) -> dict[str, Any]:
    by_key = {(r["case_id"], r["scenario"], r["method"]): r for r in rows}
    pairs = sorted({(r["case_id"], r["scenario"]) for r in rows})
    gains, losses, both, neither, cluster_diffs = [], [], 0, 0, {}
    method_successes, baseline_successes, missing = 0, 0, []
    for geometry, scenario in pairs:
        a, b = by_key.get((geometry, scenario, method)), by_key.get((geometry, scenario, baseline))
        if a is None or b is None:
            missing.append(f"{geometry}--{scenario}")
        # Missing evidence never generates a success; scientific gate separately fails.
        succeeded = bool(a and a["metrics"].get("target_met"))
        base_succeeded = bool(b and b["metrics"].get("target_met"))
        method_successes += succeeded
        baseline_successes += base_succeeded
        cluster_diffs.setdefault(geometry, []).append(int(succeeded) - int(base_succeeded))
        if succeeded and not base_succeeded:
            gains.append(f"{geometry}--{scenario}")
        elif base_succeeded and not succeeded:
            losses.append(f"{geometry}--{scenario}")
        elif succeeded:
            both += 1
        else:
            neither += 1
    effects = np.asarray([np.mean(cluster_diffs[k]) for k in sorted(cluster_diffs)])
    interval = None
    if len(effects):
        rng = np.random.default_rng(bootstrap["seed"])
        indices = rng.integers(0, len(effects), size=(bootstrap["replicates"], len(effects)))
        interval = np.quantile(effects[indices].mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "method": method,
        "baseline": baseline,
        "cases": len(pairs),
        "geometry_clusters": len(effects),
        "successes": method_successes,
        "baseline_successes": baseline_successes,
        "gained": gains,
        "lost": losses,
        "both_succeed": both,
        "both_fail": neither,
        "missing_pairs": missing,
        "success_rate_difference": float(np.mean(effects)) if len(effects) else None,
        "cluster_bootstrap": {
            "interval": interval,
            "replicates": bootstrap["replicates"],
            "seed": bootstrap["seed"],
            "confidence": 0.95,
            "unit": "geometry; dependent strata kept together",
        },
    }


def warning_analysis(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    cases, counts, buckets = [], Counter(), {}
    leads: dict[str, list[float]] = {"initial": [], "emerging": [], "unclassified": []}
    profiles = {p["case_id"]: p for p in protocol["profiles"]}
    for row in rows:
        if row["method"] != "monitor_only":
            continue
        p = profiles[row["case_id"]]
        deadline = p["deadline_ticks"] * p["gate"]["dt"]
        events = [e for e in row["warning_events"] if e["available_time_s"] < deadline]
        initial = next((e for e in events if e["requested_tick"] == 0), None)
        first = next((e for e in events if e["negative"]), None)
        missed = not row["metrics"].get("target_met", False)
        label = ("TP" if missed else "FP") if first else ("FN" if missed else "TN")
        bucket = (
            "none"
            if first is None
            else "initial"
            if first["requested_tick"] == 0
            else "emerging"
            if initial is not None and not initial["negative"]
            else "unclassified"
        )
        counts[label] += 1
        buckets.setdefault(bucket, Counter())[label] += 1
        lead = deadline - first["available_time_s"] if first is not None else None
        if label == "TP" and lead is not None:
            leads[bucket].append(lead)
        holds = protocol["scenarios"][row["scenario"]]
        onset = (min(holds) - 1) * p["gate"]["dt"] if holds else None
        post_onset = bool(
            first
            and bucket == "emerging"
            and onset is not None
            and first["available_time_s"] > onset
        )
        opportunities = (
            sum(
                t * p["gate"]["dt"] > first["available_time_s"]
                for t in range(0, p["deadline_ticks"] + 1, p["sensing_ticks"])
            )
            if first
            else 0
        )
        cases.append(
            {
                "case_id": row["case_id"],
                "scenario": row["scenario"],
                "classification": label,
                "first_warning_bucket": bucket,
                "initial_prediction": "unavailable"
                if initial is None
                else "negative"
                if initial["negative"]
                else "nonnegative",
                "first_available_time_s": first["available_time_s"] if first else None,
                "first_computed_ready_time_s": first["computed_ready_time_s"] if first else None,
                "lead_time_s": lead,
                "future_sensing_opportunities": opportunities,
                "hold_onset_s": onset,
                "emerging_after_onset": post_onset,
                "prediction_count": len(events),
            }
        )
    rates = {}
    for name, numerator_keys, denominator_keys in (
        ("false_alarm_rate", ("FP",), ("FP", "TN")),
        ("missed_failure_rate", ("FN",), ("FN", "TP")),
    ):
        numerator = sum(counts[k] for k in numerator_keys)
        denominator = sum(counts[k] for k in denominator_keys)
        geometries = sorted({c["case_id"] for c in cases})
        numerators = np.asarray(
            [
                sum(c["case_id"] == g and c["classification"] in numerator_keys for c in cases)
                for g in geometries
            ]
        )
        denominators = np.asarray(
            [
                sum(c["case_id"] == g and c["classification"] in denominator_keys for c in cases)
                for g in geometries
            ]
        )
        interval, undefined = None, 0
        if geometries:
            rng = np.random.default_rng(protocol["bootstrap"]["seed"])
            indices = rng.integers(
                0, len(geometries), size=(protocol["bootstrap"]["replicates"], len(geometries))
            )
            n, d = numerators[indices].sum(axis=1), denominators[indices].sum(axis=1)
            undefined = int(np.sum(d == 0))
            if np.mean(d > 0) >= 0.95:
                interval = np.quantile(n[d > 0] / d[d > 0], [0.025, 0.975]).tolist()
        rates[name] = {
            "numerator": numerator,
            "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "cluster_bootstrap_interval": interval,
            "undefined_bootstrap_replicates": undefined,
        }
    return {
        "scope": "Nonintervening static-route monitor stream against its own outcome; "
        "not ordinary-adaptive failure prediction or a recovered mission relabeled false.",
        "counts": {k: counts[k] for k in ("TP", "FP", "FN", "TN")},
        "rates": rates,
        "bucket_outcomes": {k: dict(v) for k, v in buckets.items()},
        "true_positive_lead_s": {k: descriptive(v) for k, v in leads.items()},
        "post_onset_emerging_counts": dict(
            Counter(c["classification"] for c in cases if c["emerging_after_onset"])
        ),
        "cases": cases,
    }


def analyze(protocol: dict[str, Any], verification: dict[str, Any]) -> dict[str, Any]:
    rows = verification["audited_executions"]
    primary = protocol["primary"]
    selected = [
        r
        for r in rows
        if r["schedule"] == primary["schedule"] and r["scenario"] in primary["scenarios"]
    ]
    comparison = paired_comparison(
        selected, primary["method"], primary["comparator"], protocol["bootstrap"]
    )
    groups = []
    numeric_metrics = (
        "mean_variance",
        "max_variance",
        "map_rmse",
        "dense_mean_variance",
        "dense_max_variance",
        "dense_map_rmse",
        "planning_compute_s",
        "charged_delay_s",
        "path_length",
        "minimum_separation",
        "receipt_count",
    )
    for schedule in protocol["schedules"]:
        for group, scenarios in [(s, [s]) for s in protocol["scenarios"]] + [
            ("all_motion_descriptive", list(protocol["scenarios"])),
            ("primary_disturbed", primary["scenarios"]),
        ]:
            chosen = [
                r for r in rows if r["schedule"] == schedule["name"] and r["scenario"] in scenarios
            ]
            summaries = {}
            for method in protocol["methods"]:
                arm = [r for r in chosen if r["method"] == method]
                complete = [r for r in arm if r["metrics"].get("status") == "completed"]
                outcomes: Counter[str] = Counter()
                for row in arm:
                    outcomes.update(row["metrics"].get("decision_outcomes", {}))
                summaries[method] = {
                    "missions": len(arm),
                    "successes": sum(bool(r["metrics"].get("target_met")) for r in arm),
                    "statuses": dict(Counter(r["metrics"].get("status") for r in arm)),
                    "invalid_audit_records": sum(not r["passed"] for r in arm),
                    "terminal_metrics": {
                        key: descriptive(
                            [r["metrics"][key] for r in complete if key in r["metrics"]]
                        )
                        for key in numeric_metrics
                    },
                    "terminal_metric_missing": len(arm) - len(complete),
                    "decision_compute_s": descriptive(
                        [v for r in arm for v in r["metrics"].get("decision_compute_s", [])]
                    ),
                    "decision_outcomes": dict(outcomes),
                    "planning_compute_total_s": sum(
                        r["metrics"].get("planning_compute_s", 0) for r in arm
                    ),
                }
            comparisons = [
                paired_comparison(chosen, method, baseline, protocol["bootstrap"])
                for baseline in ("native_adaptive", "fixed_route")
                if baseline in protocol["methods"]
                for method in protocol["methods"]
                if method != baseline
            ]
            groups.append(
                {
                    "schedule": schedule["name"],
                    "group": group,
                    "methods": summaries,
                    "comparisons": comparisons,
                    "warning": warning_analysis(chosen, protocol),
                }
            )
    interval = comparison["cluster_bootstrap"]["interval"]
    effect = comparison["success_rate_difference"]
    checks = {
        "minimum_effect": effect is not None and effect >= primary["minimum_effect"],
        "positive_interval": interval is not None
        and interval[0] > primary["lower_95_interval_must_exceed"],
        "independent_audit_passed": bool(verification["passed"]),
        "all_planned_executions": verification["expected_executions"]
        == verification["observed_executions"],
        "no_missing_primary_pairs": not comparison["missing_pairs"],
    }
    return {
        "schema_version": 1,
        "scope": protocol["scope"],
        "target": protocol["target"],
        "primary_comparison": comparison,
        "primary_gate": {
            "passed": all(checks.values()),
            "checks": checks,
            "interpretation": "Predeclared empirical criterion; completion does "
            "not require it to pass. No post-outcome tuning or secondary promotion.",
        },
        "groups": groups,
        "limits": protocol["limits"]
        + [
            "One primary contrast; all secondary intervals are descriptive and unadjusted.",
            "Geometry clusters are the independent units, not all method executions.",
            "Dense-grid values do not change the fixed primary target.",
            "Warning margins concern static-route continuation; warning quality cannot establish "
            "failure detection for the adaptive comparator.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    verification = json.loads(args.verification.read_text(encoding="utf-8"))
    if verification["protocol_sha256"] != digest(args.protocol):
        raise ValueError("Verification references a different protocol")
    if verification["results_sha256"] != digest(args.run / "results.json"):
        raise ValueError("Results changed since verification")
    result = analyze(protocol, verification)
    result.update(
        {
            "protocol_sha256": digest(args.protocol),
            "results_sha256": digest(args.run / "results.json"),
            "verification_sha256": digest(args.verification),
        }
    )
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"primary": result["primary_comparison"], "gate": result["primary_gate"]}))


if __name__ == "__main__":
    main()
