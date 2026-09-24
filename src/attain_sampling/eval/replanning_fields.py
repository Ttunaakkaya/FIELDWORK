"""Private offline matched/mismatched field replay for paired covariance-only paths.

The simulator decides locations without truth labels. This module runs only after
the paired paths are complete, creates one joint field on their coordinate union,
and reconstructs each estimator using only its own received measurements. No field
object, union labels, or noise values are exposed to online planning.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from attain_sampling.gp.exact import ExactGP
from attain_sampling.gp.protocol import FloatArray
from attain_sampling.sim.mapping import evaluate_field
from attain_sampling.sim.mapping_config import MappingConfig
from attain_sampling.sim.matched_field import IndexedObservationNoise, MatchedGPField
from attain_sampling.sim.replanning_pilot import query_grid


def _mapping_config(episode: dict[str, Any]) -> MappingConfig:
    config = episode["config"]
    return MappingConfig(**config.get("mapping", config))


def _new_gp(config: MappingConfig) -> ExactGP:
    return ExactGP(
        length_scale=config.length_scale,
        signal_variance=config.signal_variance,
        noise_variance=config.noise_std**2,
    )


def _points(receipts: list[dict[str, Any]]) -> FloatArray:
    return np.asarray([receipt["position"] for receipt in receipts], dtype=np.float64).reshape(
        -1, 2
    )


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def evaluate_paired_episodes(
    episodes: list[dict[str, Any]],
    output_dir: Path,
    field_seed: int,
    noise_seed: int,
) -> dict[str, Any]:
    """Evaluate one geometry's paired methods/budgets/conditions in a shared world.

    Save exact truth and measurement arrays for replay. The output directory must
    be absent or empty; completed or partial earlier evidence is never overwritten.
    Grid refinement and threshold sensitivity are secondary fixed diagnostics.
    Field construction and estimator/error reconstruction are offline costs.
    """
    started = time.perf_counter()
    if not episodes:
        raise ValueError("at least one episode is required")
    identifiers = [str(episode["id"]) for episode in episodes]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("episode IDs must be unique")
    configs = [_mapping_config(episode) for episode in episodes]
    config = configs[0]
    signature = (
        tuple(config.domain),
        tuple(config.grid_shape),
        config.length_scale,
        config.signal_variance,
        config.noise_std,
        config.dt,
        config.sample_period_s,
        config.duration_s,
    )
    for other in configs:
        if other.robot_count != 1 or other.gp_backend != "exact":
            raise ValueError("paired replay requires one robot and the fixed exact GP")
        other_signature = (
            tuple(other.domain),
            tuple(other.grid_shape),
            other.length_scale,
            other.signal_variance,
            other.noise_std,
            other.dt,
            other.sample_period_s,
            other.duration_s,
        )
        if other_signature != signature:
            raise ValueError("paired episodes must share geometry, kernel, noise, and clocks")
    # A new RNG seed for each exogenous condition must not silently change truth.
    mismatch_config = replace(config, seed=field_seed)
    grids = {
        "primary": query_grid(config),
        "dense20x14": query_grid(config, (20, 14)),
        "dense40x28": query_grid(config, (40, 28)),
    }
    receipt_groups = [_points(episode["receipts"]) for episode in episodes]
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("field evaluation output contains preserved evidence")
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs_hash = hashlib.sha256(
        json.dumps(episodes, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    _write_json(
        output_dir / "replay_protocol.json",
        {
            "schema": "paired-replanning-field-replay-v1",
            "episode_ids": identifiers,
            "input_episode_sha256": inputs_hash,
            "field_seed": field_seed,
            "noise_seed": noise_seed,
            "noise_variance": config.noise_std**2,
            "noise_key": "(noise_seed, original sensing tick, robot_id=0)",
            "field_query_protocol": "one joint union, all episode receipt sites and three grids",
            "mismatch_truth": "historical evaluate_field with explicit common field_seed",
            "primary_threshold": 0.55,
            "sensitivity_thresholds": [0.50, 0.55, 0.60],
            "grid_shapes": {
                "primary": list(config.grid_shape),
                "dense20x14": [20, 14],
                "dense40x28": [40, 28],
            },
        },
    )
    setup_started = time.perf_counter()
    field = MatchedGPField.from_coordinate_groups(
        [*receipt_groups, *grids.values()],
        seed=field_seed,
        length_scale=config.length_scale,
        signal_variance=config.signal_variance,
        noise_variance=config.noise_std**2,
        max_points=4096,
    )
    field.save(output_dir / "field.npz")
    noise = IndexedObservationNoise(noise_seed, config.noise_std**2)
    matched_truth = {name: field.latent(grid) for name, grid in grids.items()}
    mismatch_truth = {name: evaluate_field(grid, mismatch_config) for name, grid in grids.items()}
    world_setup_s = time.perf_counter() - setup_started
    observations: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    arrays: dict[str, Any] = {}
    for name, grid in grids.items():
        arrays[f"grid_{name}"] = grid
        arrays[f"matched_truth_{name}"] = matched_truth[name]
        arrays[f"mismatch_truth_{name}"] = mismatch_truth[name]
    for ordinal, (identifier, episode, episode_config) in enumerate(
        zip(identifiers, episodes, configs, strict=True)
    ):
        receipts = episode["receipts"]
        ticks = [receipt["tick"] for receipt in receipts]
        if len(ticks) != len(set(ticks)) or ticks != sorted(ticks):
            raise ValueError("one-robot receipt ticks must be unique and increasing")
        sample_stride = round(episode_config.sample_period_s / episode_config.dt)
        if any(not isinstance(tick, int) or tick < 0 or tick % sample_stride for tick in ticks):
            raise ValueError("receipt ticks must use the original sensing schedule")
        points = receipt_groups[ordinal]
        innovations = noise.values(ticks)
        matched_latent = field.latent(points)
        mismatch_latent = evaluate_field(points, mismatch_config)
        matched_values = matched_latent + innovations
        mismatch_values = mismatch_latent + innovations
        received = np.asarray([receipt["received"] for receipt in receipts], dtype=bool)
        matched_gp, mismatch_gp = _new_gp(config), _new_gp(config)
        matched_gp.update(points[received], matched_values[received])
        mismatch_gp.update(points[received], mismatch_values[received])
        observations[identifier] = [
            {
                "tick": tick,
                "robot_id": 0,
                "position": points[index].tolist(),
                "received": bool(received[index]),
                "noise_key": [noise_seed, tick, 0],
                "noise": float(innovations[index]),
                "matched_latent": float(matched_latent[index]),
                "matched_measurement": float(matched_values[index]),
                "mismatch_latent": float(mismatch_latent[index]),
                "mismatch_measurement": float(mismatch_values[index]),
            }
            for index, tick in enumerate(ticks)
        ]
        at_deadline = episode.get("status") == "completed" and math.isclose(
            episode.get("terminal_tick", -1) * config.dt, config.duration_s, abs_tol=1e-9
        )
        grid_metrics: dict[str, Any] = {}
        for name, grid in grids.items():
            matched_prediction = matched_gp.predict(grid, variance="latent")
            mismatch_prediction = mismatch_gp.predict(grid, variance="latent")
            variance = float(np.mean(matched_prediction.variance))
            matched_mse = float(np.mean((matched_prediction.mean - matched_truth[name]) ** 2))
            mismatch_mse = float(np.mean((mismatch_prediction.mean - mismatch_truth[name]) ** 2))
            grid_metrics[name] = {
                "point_count": len(grid),
                "mean_variance": variance,
                "max_variance": float(np.max(matched_prediction.variance)),
                "matched_mse": matched_mse,
                "matched_rmse": math.sqrt(matched_mse),
                "mismatch_mse": mismatch_mse,
                "mismatch_rmse": math.sqrt(mismatch_mse),
                "threshold_success": {
                    f"{threshold:.2f}": variance <= threshold if at_deadline else None
                    for threshold in (0.50, 0.55, 0.60)
                },
            }
            arrays[f"episode_{ordinal}_{name}_matched_mean"] = matched_prediction.mean
            arrays[f"episode_{ordinal}_{name}_mismatch_mean"] = mismatch_prediction.mean
            arrays[f"episode_{ordinal}_{name}_latent_variance"] = matched_prediction.variance
        primary = grid_metrics["primary"]
        terminal_variance = episode.get("terminal_variance")
        reconstruction_error = (
            abs(primary["mean_variance"] - float(terminal_variance))
            if terminal_variance is not None
            else None
        )
        if reconstruction_error is not None and reconstruction_error > 1e-10:
            raise ValueError("reconstructed posterior variance differs from the recorded episode")
        metrics[identifier] = {
            **primary,
            "status": episode.get("status"),
            "at_original_deadline": at_deadline,
            "samples_received": int(np.sum(received)),
            "array_episode_index": ordinal,
            "variance_reconstruction_abs_error": reconstruction_error,
            "grids": grid_metrics,
            "grid_convergence": {
                "dense20x14_minus_primary": grid_metrics["dense20x14"]["mean_variance"]
                - primary["mean_variance"],
                "dense40x28_minus_primary": grid_metrics["dense40x28"]["mean_variance"]
                - primary["mean_variance"],
                "dense40x28_minus_dense20x14": grid_metrics["dense40x28"]["mean_variance"]
                - grid_metrics["dense20x14"]["mean_variance"],
            },
        }
    _write_json(output_dir / "observations.json", observations)
    with (output_dir / "evaluation_arrays.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    result = {
        "schema": "paired-replanning-field-metrics-v1",
        "episodes": metrics,
        "world": field.metadata,
        "field_seed": field_seed,
        "noise_seed": noise_seed,
        "world_setup_s": world_setup_s,
        "amortized_world_setup_s_per_episode": world_setup_s / len(episodes),
        "total_offline_evaluation_s": time.perf_counter() - started,
        "cost_scope": (
            "private post-execution field setup and error reconstruction; no online charge"
        ),
        "interpretation": (
            "variance is expected latent MSE under the matched model, not realized error"
        ),
        "input_episode_sha256": inputs_hash,
    }
    _write_json(output_dir / "metrics.json", result)
    return result
