"""Private, persistent matched GP truth on a preregistered finite coordinate union.

Collect all paired methods' sample locations and evaluation points *before* drawing
truth. This is valid for fixed exact-GP covariance policies whose locations do not
depend on observed labels. It is not an on-demand oracle for label-adaptive paths.
The one joint draw defines every method's world; query order cannot alter it.
No interpolation, per-visit latent draws, or diagonal latent jitter is used.

Only an execution/analysis owner may hold this object. Planners receive their own
observed histories, never the truth object, union values, or another method's data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from attain_sampling.gp._linalg import _points
from attain_sampling.gp.exact import ExactGP
from attain_sampling.gp.protocol import FloatArray


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


class IndexedObservationNoise:
    """Independent sensor noise keyed by original sample index and robot ID.

    Methods in a pair reuse the same noise key even when their locations differ.
    Lost observations still own a key; extra RNG calls or losses cannot shift later
    noise. Revisiting a point at a new sample index supplies new independent noise.
    """

    def __init__(self, seed: int, variance: float) -> None:
        self.seed = _nonnegative_integer(seed, "seed")
        if not np.isfinite(variance) or variance < 0:
            raise ValueError("variance must be finite and non-negative")
        self.variance = float(variance)

    def at(self, sample_index: int, robot_id: int = 0) -> float:
        index = _nonnegative_integer(sample_index, "sample_index")
        robot = _nonnegative_integer(robot_id, "robot_id")
        sequence = np.random.SeedSequence([self.seed, 0x4D47504E, index, robot])
        return float(np.random.default_rng(sequence).normal(0.0, np.sqrt(self.variance)))

    def values(self, sample_indices: Sequence[int], robot_id: int = 0) -> FloatArray:
        return np.asarray([self.at(index, robot_id) for index in sample_indices], dtype=np.float64)


class MatchedGPField:
    """Exact finite-dimensional prior draw, with recorded floating-point error.

    The sorted coordinate union is canonical for the same set of float64 points.
    Changing that set changes the draw even under the same seed. Therefore paired
    methods MUST share one instance or a saved realization, not just a seed.
    """

    def __init__(
        self, coordinates: FloatArray, values: FloatArray, metadata: dict[str, Any]
    ) -> None:
        self._coordinates = _points(coordinates, "coordinates").copy()
        self._values = np.asarray(values, dtype=np.float64).copy()
        if self._values.shape != (len(self._coordinates),) or not np.all(np.isfinite(self._values)):
            raise ValueError("values must be finite and match coordinates")
        self._indices = {tuple(point): index for index, point in enumerate(self._coordinates)}
        if len(self._indices) != len(self._coordinates):
            raise ValueError("realized coordinates must be unique")
        self._metadata = json.loads(json.dumps(metadata))

    @classmethod
    def from_coordinate_groups(
        cls,
        groups: Iterable[FloatArray],
        *,
        seed: int,
        length_scale: float = 8.0,
        signal_variance: float = 1.0,
        noise_variance: float = 0.04,
        max_points: int = 4096,
    ) -> MatchedGPField:
        """Draw once over all trajectories and grids, deduplicating exact coordinates.

        A symmetric eigendecomposition handles numerically semidefinite kernels.
        Only tiny negative eigenvalues are clipped. Their spectral perturbation
        and full reconstruction error are recorded; material indefiniteness fails.
        The exact GP's numerical observation jitter is not physical field noise.
        """
        seed = _nonnegative_integer(seed, "seed")
        max_points = _nonnegative_integer(max_points, "max_points")
        batches = [_points(group, "coordinate group") for group in groups]
        if not batches or not any(len(batch) for batch in batches):
            raise ValueError("at least one registered coordinate is required")
        coordinates = np.unique(np.concatenate(batches, axis=0), axis=0)
        coordinates[coordinates == 0] = 0.0  # canonical signed zero for the replay hash
        if len(coordinates) > max_points:
            raise ValueError(
                f"coordinate union has {len(coordinates)} points; limit is {max_points}"
            )
        prior = ExactGP(
            length_scale=length_scale,
            signal_variance=signal_variance,
            noise_variance=noise_variance,
        )
        covariance = prior.posterior_covariance(coordinates)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        tolerance = 1e-10 * signal_variance * max(1, len(coordinates))
        if eigenvalues[0] < -tolerance:
            raise FloatingPointError("matched field covariance is materially indefinite")
        clipped = np.maximum(eigenvalues, 0.0)
        factor = eigenvectors * np.sqrt(clipped)[None, :]
        values = factor @ np.random.default_rng(seed).normal(size=len(coordinates))
        reconstruction_error = float(np.max(np.abs(factor @ factor.T - covariance)))
        metadata: dict[str, Any] = {
            "schema": "matched-gp-field-v1",
            "seed": seed,
            "mean": 0.0,
            "kernel": "ExactGP zero-mean isotropic RBF prior",
            "length_scale": length_scale,
            "signal_variance": signal_variance,
            "noise_variance": noise_variance,
            "coordinate_count": len(coordinates),
            "coordinate_sha256": hashlib.sha256(coordinates.tobytes()).hexdigest(),
            "minimum_kernel_eigenvalue": float(eigenvalues[0]),
            "negative_eigenvalues_clipped": int(np.sum(eigenvalues < 0)),
            "clipping_spectral_bound": float(max(0.0, -eigenvalues[0])),
            "factor_covariance_max_abs_error": reconstruction_error,
            "physical_latent_jitter": 0.0,
            "estimator_observation_jitter": prior.jitter,
            "query_protocol": "one shared joint union draw; exact registered coordinates only",
            "noise_protocol": (
                "separate IndexedObservationNoise(seed, variance), sample_index/robot_id"
            ),
        }
        return cls(coordinates, values, metadata)

    @property
    def coordinates(self) -> FloatArray:
        """Copy for private replay logging; never expose to a planner."""
        return self._coordinates.copy()

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def latent(self, points: FloatArray) -> FloatArray:
        """Query fixed latent values; unknown coordinates fail rather than interpolate."""
        query = _points(points, "points")
        try:
            indices = [self._indices[tuple(point)] for point in query]
        except KeyError as error:
            raise ValueError("point was not registered in the paired coordinate union") from error
        return self._values[indices].copy()

    def save(self, path: str | Path) -> None:
        """Save the realized world without overwriting any prior evidence."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            np.savez_compressed(
                stream,
                coordinates=self._coordinates,
                latent_values=self._values,
                metadata_json=np.asarray(json.dumps(self._metadata, sort_keys=True)),
            )

    @classmethod
    def load(cls, path: str | Path) -> MatchedGPField:
        """Replay the exact saved realization, independent of RNG/library changes."""
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"]))
            field = cls(data["coordinates"], data["latent_values"], metadata)
        if metadata.get("schema") != "matched-gp-field-v1":
            raise ValueError("unsupported matched field schema")
        digest = hashlib.sha256(field._coordinates.tobytes()).hexdigest()
        if digest != metadata.get("coordinate_sha256"):
            raise ValueError("saved coordinate hash does not match its metadata")
        return field
