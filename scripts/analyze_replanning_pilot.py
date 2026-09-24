"""Analyze the prespecified pilot from saved records without rerunning a planner.

Usage: python scripts/analyze_replanning_pilot.py BATCH [FOLLOWUP] --output NEW_DIR
The output directory must not exist. Geometry is the independent statistical
unit; decisions and the four conditions are averaged within geometry first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import t

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EFFECT = 0.01
PRECISION = 0.005
PRIMARY_BUDGET = 0.75
PRIMARY_THRESHOLD = "0.55"
STRONG_METHODS = {"cheap", "rollout", "reuse"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batch_contract(batch: Path) -> tuple[dict[str, dict[str, str]], dict[str, Any], list[str]]:
    """Bind coverage to the frozen sample size, not merely the files that exist."""
    protocol_path, manifest_path = batch / "protocol.json", batch / "manifest.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    methods = (
        ["adaptive", "cheap", "reuse"]
        if protocol["split"] in ("smoke", "confirmation")
        else ["adaptive"]
    )
    expected = {
        f"{geo['id']}-{condition}-{method}": {
            "geometry": geo["id"],
            "condition": condition,
            "method": method,
        }
        for geo in protocol["geometries"]
        for condition in protocol["conditions"]
        for method in methods
    }
    issues = []
    if digest(protocol_path) != manifest["protocol_sha256"]:
        raise ValueError("copied protocol hash differs from run manifest")
    if manifest["source_hashes"] != protocol["source_hashes"]:
        raise ValueError("manifest and frozen source hashes disagree")
    for key, value in (
        ("effect_threshold", EFFECT),
        ("precision_halfwidth", PRECISION),
        ("primary_budget_s", PRIMARY_BUDGET),
        ("primary_threshold", 0.55),
    ):
        if protocol[key] != value:
            raise ValueError(f"analysis differs from frozen {key}")
    if not manifest.get("finished_utc") or not manifest.get("source_unchanged"):
        issues.append("batch lacks completed unchanged-source manifest")
    missing = sorted(set(expected) - set(manifest["completed"]))
    if missing:
        issues.append(f"missing completed episodes: {missing}")
    if manifest.get("failures"):
        issues.append(f"recorded failures: {manifest['failures']}")
    return expected, manifest, issues


def interval(values: list[float]) -> dict[str, Any]:
    """Student-t interval on independent geometry means, never decision rows."""
    if not values:
        return {"n": 0, "mean": None, "ci95": None, "half_width": None}
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("non-finite statistical input")
    mean = float(a.mean())
    if len(a) < 2:
        return {"n": len(a), "mean": mean, "ci95": None, "half_width": None}
    se = float(a.std(ddof=1) / np.sqrt(len(a)))
    half = float(t.ppf(0.975, len(a) - 1) * se)
    return {
        "n": len(a),
        "mean": mean,
        "standard_error": se,
        "ci95": [mean - half, mean + half],
        "half_width": half,
    }


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "maximum": None}
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("non-finite timing input")
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
        "maximum": float(a.max()),
    }


def gate_decision(available: dict[str, Any], missed: dict[str, Any]) -> dict[str, Any]:
    summaries = {"available": available, "missed": missed}
    precise = {
        k: v["half_width"] is not None and v["half_width"] <= PRECISION
        for k, v in summaries.items()
    }
    positive = all(precise[k] and v["ci95"][0] > EFFECT for k, v in summaries.items())
    negative = any(precise[k] and v["ci95"][1] < EFFECT for k, v in summaries.items())
    return {
        "decision": "positive" if positive else "negative" if negative else "unresolved",
        "effect_threshold": EFFECT,
        "precision_half_width_target": PRECISION,
        "precision_met": precise,
        "rule": (
            "positive: both lower95 > effect and both precise; "
            "negative: either upper95 < effect and that contrast precise; otherwise unresolved"
        ),
    }


def geometry_summary(rows: list[dict[str, Any]], key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    nested: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        nested[str(row["geometry"])][str(row["condition"])].append(float(row[key]))
    by_geometry = {
        g: {
            "conditions": {c: float(np.mean(v)) for c, v in conditions.items()},
            "mean": float(np.mean([np.mean(v) for v in conditions.values()])),
        }
        for g, conditions in sorted(nested.items())
    }
    return interval([v["mean"] for v in by_geometry.values()]), by_geometry


def timing_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    stages = sorted({s for r in records for s in r.get("stages", {})})
    return {
        "worker_s": distribution([r["work_s"] for r in records]),
        "stage_s": {
            s: distribution([r.get("stages", {}).get(s, 0.0) for r in records]) for s in stages
        },
        "candidate_attempts": sum(len(r.get("records", [])) for r in records),
        "candidate_failures": sum(
            bool(c.get("failure")) for r in records for c in r.get("records", [])
        ),
        "within_budget_evaluations": sum(
            bool(c["within_budget"]) for r in records for c in r.get("records", [])
        ),
        "duplicate_cache_hits": sum(
            bool(c.get("reused")) for r in records for c in r.get("records", [])
        ),
        "prefix_reuses": sum(
            bool(c.get("prefix_reused")) for r in records for c in r.get("records", [])
        ),
        "worker_overruns": sum(r["work_s"] > r["budget_s"] for r in records if "budget_s" in r),
        "admissible_workers": sum(
            bool(r.get("admissible_worker")) for r in records if "admissible_worker" in r
        ),
    }


def diagnostic_rows(
    episodes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    gates, curves = [], []
    timing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        if episode["method"] != "adaptive" or episode["status"] != "completed":
            continue
        for diagnostic in episode.get("diagnostics", []):
            records = diagnostic["records"]
            costs = {int(r["candidate"]): r["cost"] for r in records}
            if set(costs) != set(range(len(diagnostic["family"]))):
                raise ValueError(f"incomplete oracle family in {episode['id']}")
            if any(v is None or not math.isfinite(v) for v in costs.values()):
                raise ValueError(
                    f"failed oracle candidate in {episode['id']}; no gate may be claimed"
                )
            oracle = min(costs.values())
            base = {
                "geometry": str(episode["geometry"]),
                "condition": episode["condition"],
                "episode_id": episode["id"],
                "request_tick": diagnostic["request_tick"],
            }
            strong_costs = {}
            seen = set()
            for order in diagnostic["orders"]:
                method, budget = order["method"], float(order["budget_s"])
                if (method, budget) in seen:
                    raise ValueError("duplicated diagnostic ordering")
                seen.add((method, budget))
                if (
                    order["delivery_fingerprint"] != diagnostic["delivery_fingerprint"]
                    or order["family"] != diagnostic["family"]
                ):
                    raise ValueError(
                        "ordering and oracle do not share delivery state and candidates"
                    )
                admissible = bool(order["complete"] and order["work_s"] <= budget)
                if admissible != order["admissible_worker"]:
                    raise ValueError("inconsistent recorded worker admissibility")
                selected = int(order["selected"]) if admissible else 0
                value = float(costs[selected])
                if admissible:
                    completed = {
                        int(r["candidate"]): r
                        for r in order["records"]
                        if r["within_budget"] and r["cost"] is not None
                    }
                    if selected not in completed:
                        raise ValueError("selected candidate has no finished evaluation")
                    if not math.isclose(completed[selected]["cost"], value, abs_tol=1e-10):
                        raise ValueError("ordering and oracle candidate costs disagree")
                curves.append(
                    {
                        **base,
                        "method": method,
                        "budget_s": budget,
                        "cost": value,
                        "regret": value - oracle,
                        "paid_work_s": order["work_s"],
                        "admissible_worker": admissible,
                    }
                )
                timing[f"{method}/{budget:g}"].append(order)
                if budget == PRIMARY_BUDGET and method in STRONG_METHODS:
                    strong_costs[method] = value
            if set(strong_costs) != STRONG_METHODS:
                raise ValueError("missing primary-budget strong comparator")
            gates.append(
                {
                    **base,
                    "available": float(costs[1] - oracle),
                    "missed": float(min(strong_costs.values()) - oracle),
                    "retained_cost": float(costs[0]),
                    "ordinary_cost": float(costs[1]),
                    "oracle_cost": float(oracle),
                    "strong_envelope_costs": strong_costs,
                }
            )
            curves.append(
                {
                    **base,
                    "method": "offline exhaustive",
                    "budget_s": None,
                    "cost": float(oracle),
                    "regret": 0.0,
                    "paid_work_s": diagnostic["work_s"],
                    "admissible_worker": None,
                }
            )
            timing["offline exhaustive"].append(diagnostic)
    return gates, curves, {k: timing_summary(v) for k, v in sorted(timing.items())}


def end_to_end(episodes: list[dict[str, Any]], fields: dict[str, dict[str, Any]]) -> dict[str, Any]:
    paired: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for episode in episodes:
        if episode["status"] != "completed":
            continue
        if episode["method"] not in {"adaptive", "cheap", "reuse"}:
            continue
        if episode["method"] != "adaptive" and not math.isclose(
            episode["config"]["work_budget_s"], PRIMARY_BUDGET
        ):
            continue
        key = str(episode["geometry"]), str(episode["condition"])
        if episode["method"] in paired[key]:
            raise ValueError(f"duplicate end-to-end arm: {key}, {episode['method']}")
        paired[key][episode["method"]] = episode
    output: dict[str, Any] = {}
    metric_names = [
        "terminal_variance",
        "matched_mse",
        "matched_rmse",
        "mismatch_mse",
        "mismatch_rmse",
    ]
    for method in ("cheap", "reuse"):
        rows = []
        success = {
            key: {
                "gained": 0,
                "lost": 0,
                "both_success": 0,
                "both_failure": 0,
                "missing": 0,
                "denominator": 0,
            }
            for key in ("0.50", "0.55", "0.60")
        }
        missing_pairs = []
        for (geometry, condition), arms in sorted(paired.items()):
            if "adaptive" not in arms or method not in arms:
                missing_pairs.append([geometry, condition])
                continue
            ordinary, candidate = arms["adaptive"], arms[method]
            if ordinary["status"] != "completed" or candidate["status"] != "completed":
                missing_pairs.append([geometry, condition, "failed episode"])
                continue
            a, b = fields.get(ordinary["id"], {}), fields.get(candidate["id"], {})
            row: dict[str, Any] = {"geometry": geometry, "condition": condition}
            row["terminal_variance"] = (
                candidate["terminal_variance"] - ordinary["terminal_variance"]
            )
            for key in metric_names[1:]:
                if key in a and key in b:
                    row[key] = b[key] - a[key]
            rows.append(row)
            for threshold, counts in success.items():
                sa = a.get("threshold_success", {}).get(threshold)
                sb = b.get("threshold_success", {}).get(threshold)
                if sa is None or sb is None:
                    counts["missing"] += 1
                    continue
                counts["denominator"] += 1
                key = (
                    "gained"
                    if sb and not sa
                    else "lost"
                    if sa and not sb
                    else "both_success"
                    if sa
                    else "both_failure"
                )
                counts[key] += 1
        if rows:
            output[f"{method}_minus_adaptive"] = {
                "metric_effects": {
                    key: geometry_summary([r for r in rows if key in r], key)[0]
                    for key in metric_names
                },
                "per_geometry": {
                    key: geometry_summary([r for r in rows if key in r], key)[1]
                    for key in metric_names
                },
                "paired_rows": rows,
                "missing_pairs": missing_pairs,
                "target_success": success,
                "primary_threshold": PRIMARY_THRESHOLD,
                "direction": "negative differences favor the candidate method",
            }
    return output


def field_summary(
    episodes: list[dict[str, Any]], fields: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        metrics = fields.get(episode["id"])
        if metrics is not None:
            by_method[episode["method"]].append(
                {**metrics, "geometry": str(episode["geometry"]), "condition": episode["condition"]}
            )
    output = {}
    for method, rows in sorted(by_method.items()):
        grids = sorted({grid for row in rows for grid in row.get("grids", {})})
        output[method] = {
            "episodes": len(rows),
            "metrics": {
                key: geometry_summary(rows, key)[0]
                for key in (
                    "mean_variance",
                    "matched_mse",
                    "matched_rmse",
                    "mismatch_mse",
                    "mismatch_rmse",
                )
            },
            "grids": {
                grid: {
                    key: geometry_summary(
                        [
                            {
                                "geometry": r["geometry"],
                                "condition": r["condition"],
                                key: r["grids"][grid][key],
                            }
                            for r in rows
                            if grid in r["grids"]
                        ],
                        key,
                    )[0]
                    for key in ("mean_variance", "matched_mse", "mismatch_mse")
                }
                for grid in grids
            },
            "threshold_success": {
                grid: {
                    threshold: {
                        "successes": sum(
                            r["grids"][grid]["threshold_success"][threshold] is True
                            for r in rows
                            if grid in r["grids"]
                        ),
                        "denominator": sum(
                            r["grids"][grid]["threshold_success"][threshold] is not None
                            for r in rows
                            if grid in r["grids"]
                        ),
                    }
                    for threshold in ("0.50", "0.55", "0.60")
                }
                for grid in grids
            },
            "maximum_variance_reconstruction_error": max(
                r["variance_reconstruction_abs_error"] for r in rows
            ),
        }
    return output


def figures(output: Path, curves: list[dict[str, Any]], summaries: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    methods = sorted({r["method"] for r in curves})
    for method in methods:
        groups = sorted(
            {r["budget_s"] for r in curves if r["method"] == method},
            key=lambda value: -1 if value is None else value,
        )
        points = []
        for budget in groups:
            rows = [r for r in curves if r["method"] == method and r["budget_s"] == budget]
            cost, _ = geometry_summary(rows, "cost")
            paid, _ = geometry_summary(rows, "paid_work_s")
            points.append((paid["mean"], cost["mean"], cost["half_width"] or 0))
        values = np.asarray(points)
        axes[0].errorbar(
            values[:, 0],
            values[:, 1],
            yerr=values[:, 2],
            marker="o",
            capsize=3,
            label=method,
            linestyle="none" if method == "offline exhaustive" else "-",
        )
    axes[0].set(
        xlabel="Measured worker computation per decision (s)",
        ylabel="Nominal terminal mean latent variance",
        title="Common delivery-state diagnostic; geometry 95% intervals",
    )
    axes[0].legend(fontsize=8)
    labels = ["Available family improvement", "Missed by strong cheap envelope"]
    for i, key in enumerate(("available", "missed")):
        row = summaries[key]
        axes[1].errorbar(row["mean"], i, xerr=row["half_width"] or 0, fmt="o", capsize=5)
    axes[1].axvline(EFFECT, color="firebrick", linestyle="--", label="Practical effect 0.01")
    axes[1].axvline(0, color="grey", linewidth=0.7)
    axes[1].set(
        yticks=[0, 1],
        yticklabels=labels,
        xlabel="Mean reduction in latent variance",
        title="Paired geometry effects at 0.75 s allowance",
    )
    axes[1].legend(fontsize=8)
    fig.savefig(output / "paid-computation-and-effects.png", dpi=180)
    fig.savefig(output / "paid-computation-and-effects.pdf")
    plt.close(fig)


def analyze(batches: list[Path], output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError("analysis output already exists; use a new versioned directory")
    episodes, source_hashes, fields = [], {}, {}
    coverage_issues = []
    expected_count = 0
    all_expected = set()
    seen = set()
    for batch in batches:
        expected, manifest, issues = batch_contract(batch)
        if set(expected) & all_expected:
            raise ValueError("batches have overlapping expected episodes")
        all_expected.update(expected)
        expected_count += len(expected)
        coverage_issues.extend(f"{batch}: {issue}" for issue in issues)
        for name in ("protocol.json", "manifest.json"):
            source_hashes[str((batch / name).resolve())] = digest(batch / name)
        paths = sorted((batch / "episodes").glob("*.json"))
        if not paths:
            raise ValueError(f"no raw episodes in {batch}")
        for path in paths:
            episode = json.loads(path.read_text(encoding="utf-8"))
            if episode["id"] not in expected:
                raise ValueError(f"unexpected episode {episode['id']}")
            for key, value in expected[episode["id"]].items():
                if key in episode and episode[key] != value:
                    raise ValueError(f"episode {episode['id']} has wrong {key}")
                episode[key] = value
            recorded_hash = manifest.get("raw_hashes", {}).get(path.relative_to(batch).as_posix())
            if recorded_hash is None:
                coverage_issues.append(f"{path}: missing final raw hash")
            elif digest(path) != recorded_hash:
                raise ValueError(f"raw hash mismatch: {path}")
            if episode["id"] in seen:
                raise ValueError(f"duplicate episode ID {episode['id']}; batches must be disjoint")
            seen.add(episode["id"])
            episodes.append(episode)
            source_hashes[str(path.resolve())] = digest(path)
        for path in sorted((batch / "worlds").glob("*/metrics.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if set(fields) & set(data["episodes"]):
                raise ValueError("duplicate episode field metrics")
            fields.update(data["episodes"])
            source_hashes[str(path.resolve())] = digest(path)
    if missing_ids := sorted(all_expected - seen):
        coverage_issues.append(f"raw files absent: {missing_ids}")
    rows, curves, timing = diagnostic_rows(episodes)
    if not rows:
        raise ValueError("no adaptive common-state diagnostics")
    summaries, per_geometry = {}, {}
    for key in ("available", "missed"):
        summaries[key], per_geometry[key] = geometry_summary(rows, key)
    conditions = {r["condition"] for r in rows}
    geometry_conditions = {g: set(v["conditions"]) for g, v in per_geometry["available"].items()}
    balanced = len(conditions) == 4 and all(c == conditions for c in geometry_conditions.values())
    failures = [
        {"id": r["id"], "status": r["status"], "failure": r.get("failure")}
        for r in episodes
        if r["status"] != "completed"
    ]
    gate = gate_decision(summaries["available"], summaries["missed"])
    if not balanced or failures or coverage_issues:
        gate["decision"] = "unresolved"
        gate["data_limitation"] = "unbalanced four-condition geometry coverage or failed episodes"
    per_condition = {
        condition: {
            key: geometry_summary([r for r in rows if r["condition"] == condition], key)[0]
            for key in ("available", "missed")
        }
        for condition in sorted(conditions)
    }
    online = {}
    for method in sorted({r["method"] for r in episodes}):
        arms = [r for r in episodes if r["method"] == method and r["status"] == "completed"]
        events = [event for r in arms for event in r.get("events", [])]
        online[method] = {
            **timing_summary(events),
            "episodes": len(arms),
            "events": len(events),
            "admission_s": distribution([e["admission_s"] for e in events]),
            "end_to_end_compute_s": distribution([e["elapsed_compute_s"] for e in events]),
            "worker_overruns": sum(bool(e.get("worker_overrun")) for e in events),
            "activated": sum(bool(e["activated"]) for e in events),
            "rejection_reasons": dict(Counter(e["reason"] for e in events if not e["activated"])),
            "setup_s": distribution([r["setup_s"] for r in arms]),
            "sensor_gp_assimilation_s": distribution([r["sensor_gp_assimilation_s"] for r in arms]),
            "sensor_callback_s": distribution(
                [tick["assimilation_s"] for r in arms for tick in r["trace"]]
            ),
            "sensor_callback_overruns": sum(
                tick["assimilation_s"] > r["config"]["mapping"]["dt"]
                for r in arms
                for tick in r["trace"]
            ),
            "skipped_requests": sum(len(r.get("skipped_requests", [])) for r in arms),
            "total_recorded_wall_s": sum(r["total_wall_s"] for r in arms),
        }
    report = {
        "schema": "learned-replanning-pilot-analysis-v1",
        "analysis_source_sha256": digest(Path(__file__)),
        "input_sha256": source_hashes,
        "batches": [str(p.resolve()) for p in batches],
        "episodes": len(episodes),
        "failed_episodes": failures,
        "expected_episodes": expected_count,
        "coverage_issues": coverage_issues,
        "independent_geometries": summaries["available"]["n"],
        "balanced_four_conditions": balanced,
        "gate": gate,
        "effects": summaries,
        "per_geometry": per_geometry,
        "per_condition_descriptive": per_condition,
        "decision_rows": rows,
        "budget_curve_rows": curves,
        "diagnostic_timing": timing,
        "online_timing": online,
        "end_to_end": end_to_end(episodes, fields),
        "fields": field_summary(episodes, fields),
        "scope": {
            "gate": "conditional nominal common-state headroom, not actual mission improvement",
            "strong_envelope": (
                "privileged per-decision minimum of cheap/rollout/reuse; not deployable"
            ),
            "oracle": "offline exhaustive same six candidates, all measured costs retained",
            "intervals": (
                "two-sided Student-t 95%; decisions then four conditions averaged within geometry"
            ),
            "timing": ("diagnostic workers exclude admission; online table includes admission"),
            "field_uncertainty": (
                "geometry intervals retain shared fields and all repeated conditions"
            ),
            "failure_policy": (
                "failed episodes retained; no conclusive gate with failures or missing conditions"
            ),
        },
    }
    output.mkdir(parents=True)
    (output / "analysis-v1.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    figures(output, curves, summaries)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.batches, args.output)
    print(
        json.dumps(
            {
                "gate": report["gate"],
                "effects": report["effects"],
                "episodes": report["episodes"],
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
