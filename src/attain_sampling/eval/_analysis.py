"""Shared main and ablation comparisons of the frozen M6 and M7 protocols.

Milestone modules keep their distinct comparison blocks and metric sets explicit.
The common implementation validates paired task coverage once and assembles the
same main/ablation report for either real metric set.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from attain_sampling.eval._protocol import enumerate_jobs, task_seeds
from attain_sampling.eval._statistics import (
    completed,
    pair_metrics,
    paired_metric,
    runs_for,
    stats_settings,
    target_table,
    warning_summary,
)

Record = Mapping[str, Any]
RecordIndex = dict[tuple[str, str, str], list[Record]]
MethodDescription = Callable[[Sequence[Record], str], dict[str, Any]]


def prepare_analysis(
    records: Sequence[Record], protocol: Mapping[str, Any]
) -> tuple[RecordIndex, dict[str, Any]]:
    """Index complete paired tasks in seed order, rejecting missing or repeated jobs."""
    index: RecordIndex = {}
    for record in records:
        key = (record["block"], record["variant"], record["scenario"])
        index.setdefault(key, []).append(record)
    for rows in index.values():
        rows.sort(key=lambda row: row["seed"])
    expected = {(job.block, job.variant, job.scenario) for job in enumerate_jobs(protocol)}
    if set(index) != expected:
        raise ValueError("records do not match the protocol's job list")
    seeds = task_seeds(protocol)
    for key, rows in index.items():
        if [row["seed"] for row in rows] != seeds:
            raise ValueError(f"block {key} does not cover every held-out task exactly once")
    return index, stats_settings(protocol)


def main_and_ablation(
    index: RecordIndex,
    protocol: Mapping[str, Any],
    stats: Mapping[str, Any],
    describe: MethodDescription,
    metrics: Sequence[str],
) -> dict[str, Any]:
    """Main-policy and ablation comparisons shared by both frozen studies."""
    settings = protocol["analysis"]
    primary = settings["primary"]
    pairs = [tuple(primary["comparison"]), *(tuple(pair) for pair in settings["context_pairs"])]
    blocks = protocol["blocks"]
    result: dict[str, Any] = {"main": {}, "ablation": {}}

    for scenario in blocks["main"]["scenarios"]:
        rows = index[("main", "default", scenario)]
        left, right = (runs_for(rows, method) for method in primary["comparison"])
        result["main"][scenario] = {
            "methods": {method: describe(rows, method) for method in blocks["main"]["methods"]},
            "primary": paired_metric(left, right, primary["metric"], stats),
            "pairs": {
                f"{a}-{b}": pair_metrics(runs_for(rows, a), runs_for(rows, b), metrics, stats)
                for a, b in pairs
            },
            "target_p_vs_dp": target_table(runs_for(rows, "p"), runs_for(rows, "dp")),
            "warnings": {
                method: {
                    "best": warning_summary(runs_for(rows, method), "warning"),
                    "selected": warning_summary(runs_for(rows, method), "warning_selected"),
                }
                for method in ("dp", "p")
            },
        }

    name = blocks["ablation"]["scenario"]["name"]
    reference = index[("main", "default", name)]
    for variant in blocks["ablation"]["variants"]:
        rows = index[("ablation", variant, name)]
        variant_p, full_p = runs_for(rows, "p"), runs_for(reference, "p")
        result["ablation"][variant] = {
            "method": describe(rows, "p"),
            "minus_full_p": pair_metrics(variant_p, full_p, metrics, stats),
            "minus_dp": pair_metrics(variant_p, runs_for(reference, "dp"), metrics, stats),
            "identical_to_full_p": sum(
                completed(a)
                and completed(b)
                and all(a[key] == b[key] for key in ("rmse", "mean_variance", "path_length"))
                for a, b in zip(variant_p, full_p, strict=True)
            ),
        }
    return result
