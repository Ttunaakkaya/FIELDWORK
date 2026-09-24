"""One-interval GP uncertainty with two potentially missing observations.

This is a forecast primitive, not an online recovery policy. It assumes a common,
stationary receipt probability, a Beta(1, 1) prior and exchangeable receipt history.
The four subset weights integrate over that unknown probability; the two future
receipts are conditionally independent given it, but not marginally independent.
These are arrival-model weights, never calibrated target-failure probabilities.

Each subset uses ordinary Gaussian conditioning at the supplied nominal sites
(GPML, Chapter 2, equations 2.22–2.24). It cannot anticipate motion errors, future
dropout realizations, changed kernels or label-dependent sparse-GP pruning.
https://gaussianprocess.org/gpml/chapters/RW2.pdf
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from attain_sampling.gp.exact import ExactGP
from attain_sampling.gp.protocol import FloatArray


@dataclass(frozen=True, slots=True)
class ReceiptForecast:
    """Subset order is neither, first only, second only, both observations."""

    subset_weights: tuple[float, float, float, float]
    subset_mean_variances: tuple[float, float, float, float]
    expected_mean_variance: float
    receipt_probability: float


def forecast_next_receipts(
    gp: ExactGP,
    query: FloatArray,
    next_sites: FloatArray,
    *,
    received: int,
    attempted: int,
) -> ReceiptForecast:
    """Condition on all four receipt subsets without appending fictitious data.

    Only past receipt counts belong in received/attempted. A cached cross-covariance
    and three systems of size at most 2 replace full future GP copies. The caller
    owns whether this assumption is appropriate and accounts for its online cost.
    """
    if not isinstance(gp, ExactGP):
        raise TypeError("receipt forecasting requires a fixed-parameter ExactGP")
    if type(received) is not int or type(attempted) is not int or not 0 <= received <= attempted:
        raise ValueError("receipt counts must be integers with 0 <= received <= attempted")
    query = np.asarray(query, dtype=float)
    next_sites = np.asarray(next_sites, dtype=float)
    if query.ndim != 2 or query.shape[1] != 2 or not len(query) or not np.all(np.isfinite(query)):
        raise ValueError("query must be a nonempty finite (n, 2) array")
    if next_sites.shape != (2, 2) or not np.all(np.isfinite(next_sites)):
        raise ValueError("next_sites must contain exactly two finite planar sample sites")
    prior = gp.predict(query, variance="latent").variance
    cross = gp.posterior_covariance(query, next_sites)
    noisy = gp.posterior_covariance(next_sites) + np.eye(2) * (gp.noise_variance + gp.jitter)
    means = [float(np.mean(prior))]
    for indices in ([0], [1], [0, 1]):
        selected = cross[:, indices]
        system = noisy[np.ix_(indices, indices)]
        # Normalize covariance units to avoid underflow in tiny scalar/2x2 solves.
        scale = float(np.max(np.abs(system)))
        if not np.isfinite(scale) or scale <= 0:
            raise FloatingPointError("receipt covariance has no finite positive scale")
        try:
            solved = np.linalg.solve(system / scale, selected.T / scale).T
        except np.linalg.LinAlgError as error:
            raise FloatingPointError("receipt covariance could not be solved") from error
        conditional = prior - np.sum(selected * solved, axis=1)
        if not np.all(np.isfinite(conditional)) or np.any(conditional < -1e-8 * gp.signal_variance):
            raise FloatingPointError("receipt forecast produced invalid conditional variance")
        means.append(float(np.mean(np.maximum(conditional, 0.0))))
    if not np.all(np.isfinite(means)):
        raise FloatingPointError("receipt forecast produced non-finite mean variance")
    a, b = received + 1, attempted - received + 1
    denominator = (a + b) * (a + b + 1)
    weights = (
        b * (b + 1) / denominator,
        a * b / denominator,
        a * b / denominator,
        a * (a + 1) / denominator,
    )
    return ReceiptForecast(
        subset_weights=weights,
        subset_mean_variances=(means[0], means[1], means[2], means[3]),
        expected_mean_variance=sum(w * m for w, m in zip(weights, means, strict=True)),
        receipt_probability=a / (a + b),
    )
