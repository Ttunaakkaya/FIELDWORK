"""Analyze a frozen recovery study only after an audit bound to its results hash.

Writes machine JSON once. No simulator calls, outcome filtering, or protocol changes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def distribution(values: list[float]) -> dict[str, Any]:
    observed = [value for value in values if finite(value)]
    return {
        "observed": len(observed),
        "missing": len(values) - len(observed),
        "mean": float(np.mean(observed)) if observed else None,
        "median": float(np.median(observed)) if observed else None,
        "minimum": min(observed) if observed else None,
        "maximum": max(observed) if observed else None,
        "p95": float(np.quantile(observed, 0.95)) if observed else None,
    }


def interval(values: np.ndarray, bootstrap: dict[str, Any]) -> dict[str, Any]:
    """One row per cluster; optional second column is a ratio denominator."""
    rng = np.random.default_rng(bootstrap["seed"])
    indices = rng.integers(0, len(values), (bootstrap["replicates"], len(values)))
    means = values[indices].mean(axis=1)
    if values.ndim == 2:
        samples = np.divide(
            means[:, 0], means[:, 1], out=np.full(len(means), np.nan), where=means[:, 1] > 0
        )
    else:
        samples = means
    defined = samples[np.isfinite(samples)]
    alpha = (1 - bootstrap["confidence"]) / 2
    bounds = (
        np.quantile(defined, [alpha, 1 - alpha], method="linear").tolist()
        if len(defined) >= 0.95 * len(samples)
        else None
    )
    return {
        "interval": bounds,
        "clusters": len(values),
        "replicates": len(samples),
        "undefined_replicates": len(samples) - len(defined),
    }


def resource_violations(raw: dict[str, Any], config: dict[str, Any]) -> list[str]:
    summary, problems = raw["summary"], []
    tolerance = 1e-9
    for key, bound, direction in (
        ("min_separation", config["min_separation"], -1),
        ("max_speed_observed", config["max_speed"], 1),
        ("completion_time_s", config["duration_s"], 1),
    ):
        value = summary.get(key)
        if not finite(value) or direction * (value - bound) > tolerance:
            problems.append(key)
    if raw["status"] == "completed" and (
        abs(summary["completion_time_s"] - config["duration_s"]) > tolerance
        or summary.get("samples_attempted") != 22
    ):
        problems.append("completed_mission_clock_or_sensing_count")
    if not 0 <= summary.get("samples_received", -1) <= summary.get("samples_attempted", -1) <= 22:
        problems.append("measurement_budget")
    for record in raw.get("motion", []):
        points = np.asarray(record["positions"])
        if (
            points.shape != (2, 2)
            or not np.isfinite(points).all()
            or np.any(points < -tolerance)
            or np.any(points > np.asarray(config["domain"]) + tolerance)
        ):
            problems.append("domain")
            break
    return problems


def load_rows(results_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    protocol = data["protocol"]
    cases = {case["id"]: case for case in protocol["cases"]}
    expected = {
        (schedule["id"], case["id"], method)
        for schedule in protocol["schedules"]
        for case in protocol["cases"]
        if case["block"] in schedule["blocks"]
        for method in protocol["methods"]
    }
    rows, seen = [], set()
    for record in data["missions"]:
        key = record["schedule"], record["case_id"], record["method"]
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicated mission: {key}")
        seen.add(key)
        path = (results_path.parent / record["raw_path"]).resolve()
        if not path.is_relative_to(results_path.parent.resolve()):
            raise ValueError("Raw file leaves the result directory")
        if digest(path) != record["raw_sha256"]:
            raise ValueError(f"Raw hash mismatch: {key}")
        raw = json.loads(gzip.decompress(path.read_bytes()))
        case = cases[record["case_id"]]
        config = dict(protocol["config"], **case["config_overrides"])
        success = bool(
            raw["status"] == "completed"
            and finite(raw["summary"].get("mean_variance"))
            and raw["summary"]["mean_variance"] <= config["target_mean_variance"]
        )
        if success != record["success"] or raw["summary"] != record["summary"]:
            raise ValueError(f"Raw outcome differs from result index: {key}")
        if raw["status"] != record["status"]:
            raise ValueError(f"Raw status differs from result index: {key}")
        rows.append(
            {
                **record,
                "case": case,
                "resource_violations": resource_violations(raw, config),
                "failure": raw.get("failure"),
                "decisions": [
                    {
                        **{k: v for k, v in d.items() if k not in ("warning", "table")},
                        "warning": {
                            k: v
                            for k, v in (d.get("warning") or {}).items()
                            if k not in ("forecast", "references")
                        },
                    }
                    for d in raw.get("decisions", [])
                ],
            }
        )
    if not data["complete"] or seen != expected or len(rows) != protocol["planned_missions"]:
        raise ValueError("Study is incomplete; scientific gates cannot be evaluated")
    return data, rows


def comparison(
    rows: list[dict[str, Any]], method: str, baseline: str, bootstrap: dict[str, Any]
) -> dict[str, Any]:
    reference = {r["case_id"]: r for r in rows if r["method"] == baseline}
    selected = [r for r in rows if r["method"] == method]
    if {r["case_id"] for r in selected} != set(reference):
        raise ValueError("Paired method denominator differs")
    gained, lost, clusters = [], [], {}
    for row in selected:
        difference = int(row["success"]) - int(reference[row["case_id"]]["success"])
        if difference > 0:
            gained.append(row["case_id"])
        elif difference < 0:
            lost.append(row["case_id"])
        clusters.setdefault(row["geometry_id"], []).append(difference)
    values = np.array([np.mean(clusters[key]) for key in sorted(clusters)])
    return {
        "method": method,
        "baseline": baseline,
        "cases": len(selected),
        "successes": sum(r["success"] for r in selected),
        "baseline_successes": sum(r["success"] for r in reference.values()),
        "gained": gained,
        "lost": lost,
        "both_succeed": sum(r["success"] and reference[r["case_id"]]["success"] for r in selected),
        "both_fail": sum(
            not r["success"] and not reference[r["case_id"]]["success"] for r in selected
        ),
        "success_rate_difference": float(values.mean()),
        "cluster_bootstrap": interval(values, bootstrap),
    }


def method_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    decisions = [d for row in rows for d in row["decisions"]]
    completed = [r for r in rows if r["status"] == "completed"]
    return {
        "missions": len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "failures": [
            {"case_id": r["case_id"], "failure": r["failure"]} for r in rows if r["failure"]
        ],
        "terminal": {
            key: {
                **distribution([r["summary"].get(key) for r in completed]),
                "failed_missions_excluded_from_terminal_metric": len(rows) - len(completed),
            }
            for key in ("mean_variance", "max_variance", "rmse")
        },
        "execution": {
            key: distribution([r["summary"].get(key) for r in rows])
            for key in (
                "path_length",
                "min_separation",
                "max_speed_observed",
                "samples_received",
                "samples_lost",
            )
        },
        "decision_count": len(decisions),
        "decision_time_s": distribution([d["decision_s"] for d in decisions]),
        "decision_total_s": sum(d["decision_s"] for d in decisions),
        "mission_planning_total_s": sum(r["summary"]["planning_s"] for r in rows),
        "planning_time_without_completed_decision_record_s": sum(
            r["summary"]["planning_s"] for r in rows
        )
        - sum(d["decision_s"] for d in decisions),
        "planning_time_scope": (
            "Mission planning total retains failed planning attempts; decision total covers "
            "completed records only. A small negative difference can reflect timer roundoff."
        ),
        "charged_delay_total_s": sum(d["charged_delay_s"] for d in decisions),
        "searches": sum(bool(d["search_invoked"]) for d in decisions),
        "decision_statuses": dict(Counter(d["status"] for d in decisions)),
        "resource_violation_cases": [r["case_id"] for r in rows if r["resource_violations"]],
    }


def warning_case(row: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    dt, deadline = protocol["config"]["dt"], protocol["config"]["duration_s"]

    def available(d: dict[str, Any]) -> bool:
        return bool(
            d["status"] == "activated"
            and not d["budget_exceeded"]
            and finite(d.get("ready_time_s"))
            and 0 <= d["ready_time_s"] < min(deadline, d["expiry_tick"] * dt)
            and finite(d["warning"].get("nominal_margin"))
        )

    valid = [d for d in row["decisions"] if available(d)]
    warnings = sorted(
        (d for d in valid if d["warning"]["nominal_margin"] < 0), key=lambda d: d["ready_time_s"]
    )
    initial = next((d for d in valid if d["request_tick"] == 0), None)
    first = warnings[0] if warnings else None
    initial_state = (
        "unavailable"
        if initial is None
        else "warning"
        if initial["warning"]["nominal_margin"] < 0
        else "nonnegative"
    )
    failed = not row["success"]
    classification = ("TP" if failed else "FP") if first else ("FN" if failed else "TN")
    onset = (row["case"]["pulse_ticks"][0] - 1) * dt if "pulse_ticks" in row["case"] else None
    bucket = (
        "none"
        if first is None
        else "initial"
        if first["request_tick"] == 0
        else "emerging"
        if initial_state == "nonnegative"
        else "unclassified_later"
    )
    lead = deadline - first["ready_time_s"] if first else None
    sample_times = np.arange(0, deadline + dt, protocol["config"]["sample_period_s"])
    return {
        "case_id": row["case_id"],
        "geometry_id": row["geometry_id"],
        "stratum": row["case"]["stratum"],
        "ordinary_failed": failed,
        "classification": classification,
        "initial_prediction": initial_state,
        "first_warning_bucket": bucket,
        "first_request_time_s": first["request_tick"] * dt if first else None,
        "first_available_time_s": first["ready_time_s"] if first else None,
        "last_nonnegative_available_time_s": max(
            (
                d["ready_time_s"]
                for d in valid
                if d["warning"]["nominal_margin"] >= 0
                and (first is None or d["ready_time_s"] < first["ready_time_s"])
            ),
            default=None,
        ),
        "lead_time_s": lead,
        "sensing_opportunities_after_warning": int(np.sum(sample_times > first["ready_time_s"]))
        if first
        else 0,
        "pulse_onset_s": onset,
        "emerging_after_pulse_onset": bool(
            bucket == "emerging" and onset is not None and first["ready_time_s"] > onset
        ),
        "valid_prediction_count": len(valid),
        "unavailable_prediction_count": len(row["decisions"]) - len(valid),
    }


def warning_metrics(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    records = [warning_case(r, protocol) for r in rows if r["method"] == "monitor_only"]
    counts = Counter(r["classification"] for r in records)
    rates = {}
    for name, numerator, denominator in (
        ("false_alarm_rate", "FP", ("FP", "TN")),
        ("missed_failure_rate", "FN", ("FN", "TP")),
    ):
        clusters = sorted({r["geometry_id"] for r in records})
        values = np.array(
            [
                [
                    sum(
                        r["classification"] == numerator
                        for r in records
                        if r["geometry_id"] == cluster
                    ),
                    sum(
                        r["classification"] in denominator
                        for r in records
                        if r["geometry_id"] == cluster
                    ),
                ]
                for cluster in clusters
            ],
            dtype=float,
        )
        total = sum(counts[key] for key in denominator)
        rates[name] = {
            "value": counts[numerator] / total if total else None,
            "numerator": counts[numerator],
            "denominator": total,
            "cluster_bootstrap": interval(values, protocol["analysis"]["bootstrap"]),
        }
    return {
        "scope": "Paid monitor_only, classified against its own nonintervening trajectory outcome.",
        "counts": {key: counts[key] for key in ("TP", "FP", "FN", "TN")},
        "rates": rates,
        "initial_prediction_counts": dict(Counter(r["initial_prediction"] for r in records)),
        "first_warning_bucket_counts": dict(Counter(r["first_warning_bucket"] for r in records)),
        "first_warning_bucket_outcomes": {
            bucket: dict(
                Counter(r["classification"] for r in records if r["first_warning_bucket"] == bucket)
            )
            for bucket in ("initial", "emerging", "unclassified_later", "none")
        },
        "prediction_coverage": {
            "valid": sum(r["valid_prediction_count"] for r in records),
            "unavailable": sum(r["unavailable_prediction_count"] for r in records),
            "scope": "Completed decision records only; failed attempts may have no record.",
        },
        "initially_nonnegative_cohort": {
            "cases": sum(r["initial_prediction"] == "nonnegative" for r in records),
            "outcomes": dict(
                Counter(
                    r["classification"] for r in records if r["initial_prediction"] == "nonnegative"
                )
            ),
        },
        "post_onset_eligible_cohort": {
            "scope": (
                "Late-pulse, accepted initial nonnegative prediction, "
                "no negative warning before/onset."
            ),
            "cases": [
                r["case_id"]
                for r in records
                if r["pulse_onset_s"] is not None
                and r["initial_prediction"] == "nonnegative"
                and (
                    r["first_available_time_s"] is None
                    or r["first_available_time_s"] > r["pulse_onset_s"]
                )
            ],
            "outcomes": dict(
                Counter(
                    r["classification"]
                    for r in records
                    if r["pulse_onset_s"] is not None
                    and r["initial_prediction"] == "nonnegative"
                    and (
                        r["first_available_time_s"] is None
                        or r["first_available_time_s"] > r["pulse_onset_s"]
                    )
                )
            ),
        },
        "true_positive_lead_s": {
            bucket: distribution(
                [
                    r["lead_time_s"]
                    for r in records
                    if r["classification"] == "TP" and r["first_warning_bucket"] == bucket
                ]
            )
            for bucket in ("initial", "emerging", "unclassified_later")
        },
        "emerging_post_onset_cases": [
            r["case_id"] for r in records if r["emerging_after_pulse_onset"]
        ],
        "new_execution_failure_detection_claim": (
            "Not certified by aggregate recovery success; inspect emerging/post-onset "
            "denominators and outcomes separately."
        ),
        "cases": records,
    }


def analyze(results_path: Path, verification_path: Path) -> dict[str, Any]:
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("passed") is not True or verification.get("results_sha256") != digest(
        results_path
    ):
        raise ValueError("Independent audit must pass and bind to this exact results SHA256")
    data, rows = load_rows(results_path)
    protocol = data["protocol"]
    output: dict[str, Any] = {
        "results_sha256": digest(results_path),
        "verification_sha256": digest(verification_path),
        "protocol_sha256": data["protocol_sha256"],
        "scope": protocol["scope"],
        "comparisons": [],
        "groups": [],
    }
    groups = {
        "primary_disturbed": ("motion", ["persistent", "late_pulse"]),
        "nominal": ("motion", ["nominal"]),
        "all_motion_secondary": ("motion", ["nominal", "persistent", "late_pulse"]),
        **{
            name: (block, [name])
            for name, block in (
                ("persistent", "motion"),
                ("late_pulse", "motion"),
                ("loss_025", "measurement_loss"),
                ("kernel_24", "kernel_sensitivity"),
                ("kernel_36", "kernel_sensitivity"),
            )
        },
    }
    for schedule in protocol["schedules"]:
        for group, (block, strata) in groups.items():
            selected = [
                r
                for r in rows
                if r["schedule"] == schedule["id"]
                and r["block"] == block
                and r["case"]["stratum"] in strata
            ]
            if not selected:
                continue
            for method, baseline in [
                *[(method, "B2") for method in protocol["methods"] if method != "B2"],
                ("nominal_warning", "monitor_only"),
            ]:
                output["comparisons"].append(
                    {
                        "schedule": schedule["id"],
                        "group": group,
                        **comparison(selected, method, baseline, protocol["analysis"]["bootstrap"]),
                    }
                )
            output["groups"].append(
                {
                    "schedule": schedule["id"],
                    "group": group,
                    "methods": {
                        method: method_metrics([r for r in selected if r["method"] == method])
                        for method in protocol["methods"]
                    },
                    "warning": warning_metrics(selected, protocol),
                }
            )
    primary = next(
        r
        for r in output["comparisons"]
        if r["schedule"] == protocol["primary_schedule"]
        and r["group"] == "primary_disturbed"
        and r["method"] == protocol["primary_method"]
        and r["baseline"] == protocol["primary_comparator"]
    )
    rule = protocol["analysis"]["primary_improvement_gate"]
    violations = [
        {
            "schedule": r["schedule"],
            "case_id": r["case_id"],
            "method": r["method"],
            "violations": r["resource_violations"],
        }
        for r in rows
        if r["resource_violations"]
    ]
    bounds = primary["cluster_bootstrap"]["interval"]
    checks = {
        "minimum_effect": primary["success_rate_difference"]
        >= rule["minimum_success_rate_difference"],
        "positive_interval": bounds is not None
        and bounds[0] > rule["lower_95_percent_cluster_interval_must_exceed"],
        "no_resource_violations": not violations,
        "independent_audit_passed": True,
        "all_declared_missions_present": len(rows) == protocol["planned_missions"],
    }
    output["primary_gate"] = {"passed": all(checks.values()), "checks": checks, "rule": rule}
    output["resource_violations"] = violations
    output["disturbance_associated_failures"] = []
    for schedule in protocol["schedules"]:
        ordinary = [
            r
            for r in rows
            if r["method"] == "monitor_only"
            and r["schedule"] == schedule["id"]
            and r["block"] == "motion"
        ]
        nominal = {r["geometry_id"]: r for r in ordinary if r["case"]["stratum"] == "nominal"}
        associated = [
            warning_case(r, protocol)
            for r in ordinary
            if r["case"]["stratum"] != "nominal"
            and not r["success"]
            and nominal[r["geometry_id"]]["success"]
        ]
        output["disturbance_associated_failures"].append(
            {
                "schedule": schedule["id"],
                "cases": associated,
                "scope": (
                    "Monitor-only nominal succeeds and disturbed fails at the same layout/seed. "
                    "Measured-delay differences remain; this is an association, "
                    "not a common-state causal fork."
                ),
            }
        )
    output["limitations"] = [
        "Measured wall time varies with background load; the fixed-delay schedule is diagnostic.",
        "One primary contrast. Secondary intervals are descriptive and not multiplicity adjusted.",
        "Sixteen geometry clusters limit interval precision and external validity.",
        "Mean GP variance is not actual map error. Sensitivity blocks are not pooled.",
        "Passing the recovery gate does not establish new-failure early warning "
        "or ROS benchmark transfer.",
    ]
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = analyze(args.results, args.verification)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["primary_gate"]))


if __name__ == "__main__":
    main()
