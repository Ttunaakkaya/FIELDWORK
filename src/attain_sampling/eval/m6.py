"""M6 held-out comparison: frozen protocol, job list, metrics, warnings and paired statistics.

The protocol lives in
``configs/independent/m6_protocol.yaml`` and is frozen before any held-out run: its
SHA-256 is pinned here, so a changed protocol cannot silently produce "final" results.

Everything in this module reads recorded runs only. Metrics are recomputed from the
saved comparison records, never taken from a policy's own claims, and the warning
analysis compares each method's forecast with that method's own mission outcome.

What this module does not claim
-------------------------------
A paired difference on 40 synthetic tasks is evidence about this simulator, these
fields and these disturbances. It is not a statistical guarantee elsewhere. A forecast
above the target says that the evaluated plan misses it, not that every executable
route does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Keep historical imports stable for notebooks, validators and batch scripts.
from attain_sampling.eval._analysis import main_and_ablation, prepare_analysis
from attain_sampling.eval._metrics import FORECAST_METHODS as FORECAST_METHODS
from attain_sampling.eval._metrics import FORECAST_TOLERANCE as FORECAST_TOLERANCE
from attain_sampling.eval._metrics import (
    hold_continued_forecast,
    run_metrics,
    warning_series,
)
from attain_sampling.eval._metrics import one_step_forecast_errors as one_step_forecast_errors
from attain_sampling.eval._protocol import (
    Job,
    ProtocolError,
    enumerate_jobs,
    job_config,
    protocol_digest,
    task_seeds,
)
from attain_sampling.eval._protocol import load_protocol as _load_protocol
from attain_sampling.eval._statistics import DESCRIBE_METRICS as DESCRIBE_METRICS
from attain_sampling.eval._statistics import PAIR_METRICS as PAIR_METRICS
from attain_sampling.eval._statistics import (
    describe_method,
    pair_metrics,
    paired_metric,
    paired_statistics,
    runs_for,
    target_table,
    warning_summary,
)

__all__ = [
    "FROZEN_PROTOCOL_SHA256",
    "METHOD_CODES",
    "PROTOCOL_PATH",
    "Job",
    "ProtocolError",
    "enumerate_jobs",
    "hold_continued_forecast",
    "job_config",
    "load_protocol",
    "paired_statistics",
    "protocol_digest",
    "run_metrics",
    "task_seeds",
    "warning_series",
    "analyze",
    "describe_method",
    "paired_metric",
    "target_table",
    "warning_summary",
]


PROTOCOL_PATH = Path(__file__).resolve().parents[3] / "configs" / "independent" / "m6_protocol.yaml"
FROZEN_PROTOCOL_SHA256 = "b409016561c4116cb69a169205754ec46d047695cead9ca03f7a3449dcb80ee2"
METHOD_CODES = {"sweep": "B0", "greedy": "B1", "adaptive": "B2", "dp": "B3", "p": "P"}
BLOCKS = ("main", "ablation", "sogp", "mismatch")


def load_protocol(
    path: Path = PROTOCOL_PATH,
    *,
    require_frozen: bool = True,
    frozen_sha256: str = FROZEN_PROTOCOL_SHA256,
    blocks: tuple[str, ...] = BLOCKS,
) -> dict[str, Any]:
    """Load and validate a protocol; by default refuse anything but the frozen M6 file."""
    return _load_protocol(
        path, require_frozen=require_frozen, frozen_sha256=frozen_sha256, blocks=blocks
    )


def analyze(records: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """The pre-declared M6 analysis over every job record of one batch."""
    index, stats = prepare_analysis(records, protocol)
    result = main_and_ablation(index, protocol, stats, describe_method, PAIR_METRICS)
    result.update({"sogp": {}, "mismatch": {}})
    blocks = protocol["blocks"]

    for block, label, metrics in (
        ("sogp", "minus_exact", PAIR_METRICS),
        ("mismatch", "minus_matched", ("rmse", "mean_variance", "max_variance")),
    ):
        name = blocks[block]["scenario"]["name"]
        reference = index[("main", "default", name)]
        methods = blocks[block]["methods"]
        for variant in blocks[block]["variants"]:
            rows = index[(block, variant, name)]
            result[block][variant] = {
                "methods": {method: describe_method(rows, method) for method in methods},
                "p-dp": pair_metrics(
                    runs_for(rows, "p"), runs_for(rows, "dp"), PAIR_METRICS, stats
                ),
                label: {
                    method: pair_metrics(
                        runs_for(rows, method), runs_for(reference, method), metrics, stats
                    )
                    for method in methods
                },
            }
    return result
