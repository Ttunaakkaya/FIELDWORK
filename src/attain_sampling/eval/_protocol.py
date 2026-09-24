"""Frozen protocol validation and deterministic paired-job construction.

Milestone modules own their protocol file, hash and block names. This module owns
how every protocol is validated and resolved into simulator configurations.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from attain_sampling.demo.runner import SCENARIOS, scenario_config
from attain_sampling.sim.mapping import AVAILABLE_METHODS, MappingConfig

_OVERRIDABLE = {
    "duration_s",
    "dp_motion_primitives",
    "p_controller_rollout",
    "p_retain_plan",
    "p_event_triggers",
    "gp_backend",
    "sogp_max_basis",
    "length_scale",
}


class ProtocolError(ValueError):
    """Raised when the protocol is malformed or differs from the frozen version."""


def protocol_digest(text: str) -> str:
    """SHA-256 of the protocol text with LF line endings, whatever the checkout uses."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def load_protocol(
    path: Path,
    *,
    require_frozen: bool = True,
    frozen_sha256: str,
    blocks: tuple[str, ...],
) -> dict[str, Any]:
    """Load a protocol and validate its pin, task separation, methods and settings."""
    text = path.read_text(encoding="utf-8")
    digest = protocol_digest(text)
    if require_frozen and digest != frozen_sha256:
        raise ProtocolError(
            f"{path.name} differs from the frozen protocol ({digest[:12]} != "
            f"{frozen_sha256[:12]}); results from a changed protocol are "
            "development evidence and need a new task set"
        )
    protocol = yaml.safe_load(text)
    if not isinstance(protocol, dict) or protocol.get("schema_version") != 1:
        raise ProtocolError("protocol must be a schema-v1 mapping")
    tasks = protocol.get("tasks", {})
    seeds = task_seeds(protocol)
    overlap = sorted(set(seeds) & set(tasks.get("development_seeds", [])))
    for low, high in tasks.get("excluded_seed_ranges", []):
        overlap += [seed for seed in seeds if low <= seed <= high]
    if overlap:
        raise ProtocolError(f"held-out seeds overlap development seeds: {sorted(overlap)}")
    if set(protocol.get("blocks", {})) != set(blocks):
        raise ProtocolError(f"protocol blocks must be exactly {blocks}")
    for name, block in protocol["blocks"].items():
        methods = block.get("methods", [])
        if not methods or any(method not in AVAILABLE_METHODS for method in methods):
            raise ProtocolError(f"block {name} has unknown or no methods")
        scenarios = _block_scenarios(name, block)
        for scenario in scenarios.values():
            if scenario.get("base") not in SCENARIOS:
                raise ProtocolError(f"block {name} uses an unknown base scenario")
            _check_overrides(name, {k: v for k, v in scenario.items() if k != "base"})
        for overrides in block.get("variants", {}).values():
            _check_overrides(name, overrides)
    target = protocol.get("target", {}).get("value")
    if target != protocol.get("settings", {}).get("target_mean_variance"):
        raise ProtocolError("the target value and target_mean_variance setting must agree")
    return {**protocol, "sha256": digest}


def _check_overrides(block: str, overrides: Mapping[str, Any]) -> None:
    unknown = set(overrides) - _OVERRIDABLE
    if unknown:
        raise ProtocolError(f"block {block} overrides unsupported settings: {sorted(unknown)}")


def _block_scenarios(name: str, block: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    if name == "main":
        return {key: dict(value) for key, value in block.get("scenarios", {}).items()}
    scenario = dict(block.get("scenario", {}))
    label = scenario.pop("name", None)
    if not label:
        raise ProtocolError(f"block {name} needs one named scenario")
    return {label: scenario}


def task_seeds(protocol: Mapping[str, Any]) -> list[int]:
    """Held-out task seeds; a development smoke batch may override them in memory only."""
    tasks = protocol["tasks"]
    if "seed_override" in tasks:
        return [int(seed) for seed in tasks["seed_override"]]
    start, count = tasks["seed_start"], tasks["seed_count"]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (start, count)):
        raise ProtocolError("seed_start and seed_count must be integers")
    if start < 0 or count < 1:
        raise ProtocolError("seeds must be non-negative and at least one task is needed")
    return list(range(start, start + count))


@dataclass(frozen=True, slots=True)
class Job:
    """One paired comparison: every listed method on the same task."""

    block: str
    variant: str
    scenario: str
    base: str
    seed: int
    methods: tuple[str, ...]
    overrides: tuple[tuple[str, Any], ...] = field(default=())

    @property
    def label(self) -> str:
        return f"{self.block}-{self.variant}-{self.scenario}-s{self.seed}"


def enumerate_jobs(protocol: Mapping[str, Any]) -> list[Job]:
    """Every paired comparison the protocol asks for, in a fixed order."""
    jobs: list[Job] = []
    seeds = task_seeds(protocol)
    for name in protocol["blocks"]:
        block = protocol["blocks"][name]
        methods = tuple(block["methods"])
        variants = block.get("variants") or {"default": {}}
        for scenario, spec in _block_scenarios(name, block).items():
            scenario_overrides = {k: v for k, v in spec.items() if k != "base"}
            for variant, overrides in variants.items():
                merged = {**scenario_overrides, **overrides}
                for seed in seeds:
                    jobs.append(
                        Job(
                            block=name,
                            variant=variant,
                            scenario=scenario,
                            base=spec["base"],
                            seed=seed,
                            methods=methods,
                            overrides=tuple(sorted(merged.items())),
                        )
                    )
    return jobs


def job_config(job: Job, protocol: Mapping[str, Any]) -> MappingConfig:
    """The exact simulator configuration of one job."""
    tasks, settings = protocol["tasks"], protocol["settings"]
    config = scenario_config(
        job.base,
        robots=tasks["robots"],
        seed=job.seed,
        duration_s=tasks["duration_s"],
        gp_backend=tasks["gp_backend"],
        controller=tasks["controller"],
        model=tasks.get("model", "holonomic"),
        dp_horizon_steps=settings["dp_horizon_steps"],
        dp_grid_shape=tuple(settings["dp_grid_shape"]),
        dp_travel_weight=settings["dp_travel_weight"],
        p_switch_margin=settings["p_switch_margin"],
        p_deviation_trigger_m=settings["p_deviation_trigger_m"],
        p_intervention_trigger_mps=settings["p_intervention_trigger_mps"],
        p_max_rollout_candidates=settings["p_max_rollout_candidates"],
        target_mean_variance=settings["target_mean_variance"],
    )
    return replace(config, **dict(job.overrides))
