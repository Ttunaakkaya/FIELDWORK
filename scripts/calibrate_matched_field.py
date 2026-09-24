"""Bounded, independently drawn matched-field calibration with preserved raw data.

Run from the repository root with the existing environment. The output directory
is new by default; an explicit --resume reuses only matching completed checkpoints.
The draw is the independent unit, not the correlated spatial evaluation points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import scipy
from scipy.stats import t

from attain_sampling.gp.exact import ExactGP
from attain_sampling.sim.matched_field import IndexedObservationNoise, MatchedGPField

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def write_json(path: Path, content: dict[str, Any]) -> None:
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def interval(values: np.ndarray) -> dict[str, Any]:
    mean = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    half_width = float(t.ppf(0.975, len(values) - 1) * standard_error)
    return {
        "mean": mean,
        "standard_error": standard_error,
        "ci95": [mean - half_width, mean + half_width],
        "half_width": half_width,
        "independent_units": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=2048)
    parser.add_argument("--field-seed-start", type=int, default=440000)
    parser.add_argument("--noise-seed-start", type=int, default=880000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.draws < 32:
        parser.error("at least 32 independent draws are required")
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or root / "outputs/learned-replanning-pilot/calibration" / f"run-{stamp}"
    if output.exists() and not args.resume:
        parser.error("output already exists; choose a new path or explicit --resume")
    output.mkdir(parents=True, exist_ok=True)
    parameters = {"length_scale": 5.5, "signal_variance": 1.0, "noise_variance": 0.04}
    axis = np.linspace(-10.0, 10.0, 7)
    query = np.array([(x, y) for x in axis for y in axis])
    training = np.array(
        [[-5.0, -5.0], [0.0, -3.0], [5.0, -2.0], [6.0, 5.0], [0.0, 6.0], [-6.0, 2.0], [-5.0, -5.0]]
    )
    sources = [
        "src/attain_sampling/sim/matched_field.py",
        "src/attain_sampling/gp/exact.py",
        "src/attain_sampling/gp/_linalg.py",
        "scripts/calibrate_matched_field.py",
    ]
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources}
    protocol = {
        "schema": "matched-gp-calibration-v1",
        "draws": args.draws,
        "field_seed_start": args.field_seed_start,
        "noise_seed_start": args.noise_seed_start,
        "parameters": parameters,
        "query_points": query.tolist(),
        "training_points": training.tolist(),
        "sample_indices": list(range(len(training))),
        "primary_quantity": "draw-mean spatial latent MSE minus mean latent posterior variance",
        "independent_unit": "joint latent world and its independently keyed sensor noise",
        "interval": "two-sided 95% Student t over independent draw means",
        "precision_target": "MSE CI half-width <= 10% of mean posterior variance",
        "secondary_checks": "joint covariance, pointwise coverage, noise moments, exact formulas",
        "source_sha256": hashes,
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            parser.error("resume protocol/source hashes differ from the preserved run")
    else:
        write_json(protocol_path, protocol)
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "command": sys.argv,
        "thread_environment": {
            name: os.environ.get(name)
            for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
        },
        "started_utc": datetime.now(UTC).isoformat(),
    }
    if not (output / "environment.json").exists():
        write_json(output / "environment.json", environment)
    prior = ExactGP(**parameters)
    coordinate_union = np.unique(np.concatenate([training, query]), axis=0)
    prior_covariance = prior.posterior_covariance(coordinate_union)
    cross = prior.posterior_covariance(query, training)
    train_covariance = prior.posterior_covariance(training)
    physical_noisy_covariance = train_covariance + parameters["noise_variance"] * np.eye(
        len(training)
    )
    regularized = physical_noisy_covariance + prior.jitter * np.eye(len(training))
    gain = np.linalg.solve(regularized, cross.T).T
    unregularized_gain = np.linalg.solve(physical_noisy_covariance, cross.T).T
    exact_variance = parameters["signal_variance"] - np.sum(unregularized_gain * cross, axis=1)
    numerical_variance = parameters["signal_variance"] - np.sum(gain * cross, axis=1)
    # Actual unconditional MSE of the numerical estimator under physical truth/noise.
    numerical_expected_mse = (
        parameters["signal_variance"]
        - 2 * np.sum(gain * cross, axis=1)
        + np.sum((gain @ physical_noisy_covariance) * gain, axis=1)
    )
    batch_size = 128
    started = time.perf_counter()
    rows: list[dict[str, np.ndarray]] = []
    try:
        for lower in range(0, args.draws, batch_size):
            upper = min(lower + batch_size, args.draws)
            checkpoint = output / f"draws-{lower:06d}-{upper:06d}.npz"
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    rows.append({key: saved[key].copy() for key in saved.files})
                continue
            batch: dict[str, list[Any]] = {
                key: []
                for key in [
                    "draw_index",
                    "latent_union",
                    "observations",
                    "noise",
                    "posterior_mean",
                    "posterior_variance",
                    "latent_squared_error",
                    "pointwise_coverage",
                    "repeat_visit_difference",
                    "posterior_formula_max_abs_error",
                    "factor_covariance_max_abs_error",
                    "construction_seconds",
                ]
            }
            for draw in range(lower, upper):
                before = time.perf_counter()
                field = MatchedGPField.from_coordinate_groups(
                    [training, query], seed=args.field_seed_start + draw, **parameters
                )
                construction_seconds = time.perf_counter() - before
                noise = IndexedObservationNoise(
                    args.noise_seed_start + draw, parameters["noise_variance"]
                ).values(list(range(len(training))))
                observed = field.latent(training) + noise
                gp = ExactGP(**parameters)
                gp.update(training, observed)
                posterior = gp.predict(query, variance="latent")
                squared_error = (field.latent(query) - posterior.mean) ** 2
                entries = {
                    "draw_index": draw,
                    "latent_union": field.latent(coordinate_union),
                    "observations": observed,
                    "noise": noise,
                    "posterior_mean": posterior.mean,
                    "posterior_variance": posterior.variance,
                    "latent_squared_error": squared_error,
                    "pointwise_coverage": squared_error <= 1.96**2 * posterior.variance,
                    "repeat_visit_difference": field.latent(training)[0]
                    - field.latent(training)[-1],
                    "posterior_formula_max_abs_error": np.max(
                        np.abs(posterior.mean - gain @ observed)
                    ),
                    "factor_covariance_max_abs_error": field.metadata[
                        "factor_covariance_max_abs_error"
                    ],
                    "construction_seconds": construction_seconds,
                }
                for key, value in entries.items():
                    batch[key].append(value)
                if draw == 0 and not (output / "representative_world.npz").exists():
                    field.save(output / "representative_world.npz")
            converted = {key: np.asarray(value) for key, value in batch.items()}
            with checkpoint.open("xb") as stream:
                np.savez_compressed(stream, **converted)
            rows.append(converted)
            print(f"calibration {upper}/{args.draws} independent draws", flush=True)
        combined = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
        if not np.array_equal(combined["draw_index"], np.arange(args.draws)):
            raise ValueError("checkpoint draw indices are not the complete declared sequence")
        mean_variance = float(np.mean(combined["posterior_variance"]))
        draw_mse = np.mean(combined["latent_squared_error"], axis=1)
        mse_summary = interval(draw_mse)
        gap_summary = interval(draw_mse - mean_variance)
        noise = combined["noise"]
        empirical_covariance = np.cov(combined["latent_union"], rowvar=False)
        covariance_error = empirical_covariance - prior_covariance
        # Gaussian sample-covariance SE, used descriptively with all pairs retained.
        diagonal = np.diag(prior_covariance)
        covariance_se = np.sqrt(
            (prior_covariance**2 + np.outer(diagonal, diagonal)) / (args.draws - 1)
        )
        summary = {
            "status": "complete",
            "completed_draws": args.draws,
            "failed_draws": 0,
            "query_point_count": len(query),
            "coordinate_union_count": len(coordinate_union),
            "mean_latent_posterior_variance": mean_variance,
            "realized_spatial_mse": mse_summary,
            "mse_minus_variance": gap_summary,
            "mse_to_variance_ratio": interval(draw_mse / mean_variance),
            "precision_target_met": mse_summary["half_width"] <= 0.1 * mean_variance,
            "variance_inside_mse_95pct_interval": mse_summary["ci95"][0]
            <= mean_variance
            <= mse_summary["ci95"][1],
            "spatial_mean_pointwise_95pct_coverage": interval(
                np.mean(combined["pointwise_coverage"], axis=1)
            ),
            "noise_mean_by_draw": interval(np.mean(noise, axis=1)),
            "noise_second_moment_by_draw": interval(np.mean(noise**2, axis=1)),
            "noise_repeat_indices_correlation": float(np.corrcoef(noise[:, 0], noise[:, -1])[0, 1]),
            "prior_covariance_relative_frobenius_error": float(
                np.linalg.norm(covariance_error) / np.linalg.norm(prior_covariance)
            ),
            "prior_covariance_max_standardized_error": float(
                np.max(np.abs(covariance_error / covariance_se))
            ),
            "repeat_visit_max_abs_difference": float(
                np.max(np.abs(combined["repeat_visit_difference"]))
            ),
            "posterior_formula_max_abs_error": float(
                np.max(combined["posterior_formula_max_abs_error"])
            ),
            "factor_covariance_max_abs_error": float(
                np.max(combined["factor_covariance_max_abs_error"])
            ),
            "regularization_variance_max_abs_difference": float(
                np.max(np.abs(numerical_variance - exact_variance))
            ),
            "regularization_expected_mse_max_abs_difference": float(
                np.max(np.abs(numerical_expected_mse - numerical_variance))
            ),
            "construction_seconds_quantiles": np.quantile(
                combined["construction_seconds"], [0, 0.5, 0.95, 1]
            ).tolist(),
            "analysis_elapsed_seconds_this_invocation": time.perf_counter() - started,
            "interpretation": (
                "Matched latent variance is conditional expected spatial MSE "
                "(up to recorded numerical regularization); it is not realized MSE, "
                "mean RMSE, or a mismatch guarantee."
            ),
            "checkpoints": [path.name for path in sorted(output.glob("draws-*.npz"))],
            "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        }
        if not (output / "raw_draws.npz").exists():
            with (output / "raw_draws.npz").open("xb") as stream:
                np.savez_compressed(
                    stream,
                    coordinates=coordinate_union,
                    query=query,
                    training=training,
                    expected_prior_covariance=prior_covariance,
                    empirical_prior_covariance=empirical_covariance,
                    **combined,
                )
        summary_path = output / (
            "summary-resumed.json" if (output / "summary.json").exists() else "summary.json"
        )
        write_json(summary_path, summary)
        figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
        point_mse = np.mean(combined["latent_squared_error"], axis=0)
        point_se = np.std(combined["latent_squared_error"], axis=0, ddof=1) / np.sqrt(args.draws)
        axes[0].errorbar(
            numerical_variance, point_mse, yerr=1.96 * point_se, fmt="o", ms=3, alpha=0.75
        )
        lim = (
            max(float(np.max(point_mse + 1.96 * point_se)), float(np.max(numerical_variance)))
            * 1.04
        )
        axes[0].plot([0, lim], [0, lim], "k--", lw=1)
        axes[0].set(
            xlabel="Latent posterior variance",
            ylabel="Average latent squared error",
            title="49 correlated evaluation points",
        )
        ratio = summary["mse_to_variance_ratio"]
        axes[1].errorbar([0], [ratio["mean"]], yerr=[ratio["half_width"]], fmt="o", capsize=7)
        axes[1].axhline(1.0, color="black", ls="--", lw=1)
        axes[1].set(
            xticks=[0],
            xticklabels=["Spatial MSE / mean variance"],
            ylabel="Ratio and draw-level 95% CI",
            title=f"{args.draws:,} independent fields/noise draws",
        )
        axes[1].set_xlim(-0.8, 0.8)
        figure.savefig(output / "calibration.png", dpi=170)
        plt.close(figure)
        print(json.dumps({"output": str(output), "summary": summary}, indent=2))
    except Exception:
        failure_path = output / f"failure-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json"
        write_json(failure_path, {"status": "failed", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
