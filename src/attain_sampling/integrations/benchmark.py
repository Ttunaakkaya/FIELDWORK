"""Received measurements on an explicit, fixed simulation sensing clock.

This boundary owns the GP, not the vehicle, ROS clock or sensor. The acquisition
provider must supply the actual pose and a scalar environmental measurement at
an exact sensing epoch. Benchmark coverage importance is not that measurement.
Wall-clock ROS poses need a separately specified acquisition policy; this class
does not interpolate, relabel stale poses, or infer measurements from commands.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np

from attain_sampling.gp.exact import ExactGP
from attain_sampling.gp.protocol import FloatArray


@dataclass(frozen=True, slots=True)
class MeasurementReceipt:
    robot: int
    acquired_ns: int
    received_ns: int
    xy: tuple[float, float]
    value: float
    frame: str = "world"


@dataclass(frozen=True, slots=True)
class MeasurementState:
    receipts: tuple[MeasurementReceipt, ...]
    last_received_ns: int
    mean: tuple[float, ...]
    latent_variance: tuple[float, ...]

    @property
    def observation_count(self) -> int:
        return len(self.receipts)

    @property
    def mean_latent_variance(self) -> float:
        return sum(self.latent_variance) / len(self.latent_variance)

    @property
    def max_latent_variance(self) -> float:
        return max(self.latent_variance)


class EpochMeasurementBridge:
    """Assimilate explicit receipts and expose immutable fixed-query snapshots.

    Timestamps are integer nanoseconds relative to mission start. Only admitted
    receipts count as observations; missing epochs do not change the posterior.
    This serial callback boundary is not a concurrent ROS executor or a monitor
    of the mission target, safety, attempted acquisitions, or measurement loss.
    """

    def __init__(
        self,
        *,
        robots: int,
        sensing_period_ns: int,
        deadline_ns: int,
        query: FloatArray,
        length_scale: float,
        signal_variance: float,
        noise_variance: float,
    ) -> None:
        for name, value, minimum in (
            ("robots", robots, 1),
            ("sensing_period_ns", sensing_period_ns, 1),
            ("deadline_ns", deadline_ns, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        points = np.asarray(query, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) == 0
            or not np.all(np.isfinite(points))
        ):
            raise ValueError("query must contain finite points with nonempty shape (n, 2)")
        self._robots = robots
        self._sensing_period_ns = sensing_period_ns
        self._deadline_ns = deadline_ns
        self._query = points.copy()
        self._belief = ExactGP(
            length_scale=length_scale,
            signal_variance=signal_variance,
            noise_variance=noise_variance,
        )
        self._receipts: tuple[MeasurementReceipt, ...] = ()
        self._last_received_ns = 0
        self._seen: set[tuple[int, int]] = set()

    def read(self) -> MeasurementState:
        prediction = self._belief.predict(self._query, variance="latent")
        return MeasurementState(
            self._receipts,
            self._last_received_ns,
            tuple(float(x) for x in prediction.mean),
            tuple(float(x) for x in prediction.variance),
        )

    def copy_belief(self) -> ExactGP:
        """Return an isolated planning snapshot containing only admitted receipts.

        Forecasting or hypothetical updates on this copy cannot change the live
        posterior, receipt ledger, or available sensing epochs.
        """
        return deepcopy(self._belief)

    def ingest(self, receipt: MeasurementReceipt) -> None:
        """Admit one receipt atomically, or raise without changing any state.

        Acquisition order may differ from arrival order. Receipt timestamps must
        be nondecreasing, including across robots. ValueError denotes an invalid
        receipt; FloatingPointError denotes failed numerical assimilation.
        """
        if type(receipt.robot) is not int or not 0 <= receipt.robot < self._robots:
            raise ValueError("Unknown robot: a configured integer robot ID is required")
        if receipt.frame != "world":
            raise ValueError("Measurement frame must be world")
        if type(receipt.acquired_ns) is not int or type(receipt.received_ns) is not int:
            raise ValueError("Acquisition and receipt timestamps must be integer nanoseconds")
        if not 0 <= receipt.acquired_ns <= receipt.received_ns <= self._deadline_ns:
            raise ValueError("Receipt must follow acquisition within the original deadline")
        if receipt.received_ns < self._last_received_ns:
            raise ValueError("Receipt clock cannot move backward")
        if receipt.acquired_ns % self._sensing_period_ns:
            raise ValueError("Acquisition is not at a prescribed sensing epoch")
        if len(receipt.xy) != 2 or not all(isfinite(x) for x in (*receipt.xy, receipt.value)):
            raise ValueError("Finite two-dimensional coordinates and measurement required")
        key = (receipt.robot, receipt.acquired_ns)
        if key in self._seen:
            raise ValueError("Duplicate acquisition")
        accepted = MeasurementReceipt(
            receipt.robot,
            receipt.acquired_ns,
            receipt.received_ns,
            (float(receipt.xy[0]), float(receipt.xy[1])),
            float(receipt.value),
            receipt.frame,
        )
        # ExactGP.update defers factorization. Validate the actual posterior on
        # a candidate so a failed solve cannot consume a sensor epoch.
        candidate = deepcopy(self._belief)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            candidate.update(np.array([accepted.xy]), np.array([accepted.value]))
            try:
                prediction = candidate.predict(self._query, variance="latent")
            except ValueError as error:
                # SciPy reports a non-finite intermediate solve as ValueError.
                raise FloatingPointError(
                    "GP assimilation could not form a finite posterior"
                ) from error
            if not np.all(np.isfinite(prediction.mean)):
                raise FloatingPointError("GP assimilation produced a non-finite posterior mean")
        self._belief = candidate
        self._receipts += (accepted,)
        self._last_received_ns = accepted.received_ns
        self._seen.add(key)
