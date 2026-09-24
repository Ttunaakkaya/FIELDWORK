"""Every historical evaluator rejects incomplete or duplicated paired task sets."""

from __future__ import annotations

import copy
from types import ModuleType
from typing import Any

import pytest

from attain_sampling.eval import m6, m7, m7_v2


@pytest.fixture(params=[m6, m7, m7_v2], ids=["m6", "m7", "m7v2"])
def batch(
    request: pytest.FixtureRequest,
) -> tuple[ModuleType, dict[str, Any], list[dict[str, Any]]]:
    module: ModuleType = request.param
    protocol = copy.deepcopy(module.load_protocol())
    protocol["tasks"]["seed_override"] = [7, 19]
    records = [
        {
            "block": job.block,
            "variant": job.variant,
            "scenario": job.scenario,
            "seed": job.seed,
            "runs": {},
        }
        for job in module.enumerate_jobs(protocol)
    ]
    return module, protocol, records


@pytest.mark.parametrize("change", ["missing_task", "duplicate_task", "wrong_task"])
def test_analysis_requires_each_task_exactly_once(
    batch: tuple[ModuleType, dict[str, Any], list[dict[str, Any]]], change: str
) -> None:
    module, protocol, records = batch
    if change == "missing_task":
        records.pop()
    elif change == "duplicate_task":
        records.append(records[-1])
    else:
        records[-1] = {**records[-1], "seed": 31}

    # Reject invalid pairing before consulting a run's metrics.
    with pytest.raises(ValueError, match="every held-out task exactly once"):
        module.analyze(records, protocol)


@pytest.mark.parametrize("change", ["missing_block", "extra_block"])
def test_analysis_requires_exactly_the_declared_comparisons(
    batch: tuple[ModuleType, dict[str, Any], list[dict[str, Any]]], change: str
) -> None:
    module, protocol, records = batch
    if change == "missing_block":
        records = [record for record in records if record["block"] != "ablation"]
    else:
        records.append({**records[-1], "block": "undeclared"})

    with pytest.raises(ValueError, match="protocol's job list"):
        module.analyze(records, protocol)
