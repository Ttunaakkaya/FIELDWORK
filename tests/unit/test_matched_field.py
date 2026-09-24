"""Persistent joint truth, indexed noise, and posterior calibration contracts."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from attain_sampling.gp.exact import ExactGP
from attain_sampling.sim.matched_field import IndexedObservationNoise, MatchedGPField


def test_paired_routes_repeated_queries_and_registration_order_share_truth() -> None:
    first = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [0.0, 0.0]])
    second = np.array([[2.0, 3.0], [1.0, 2.0]])
    field = MatchedGPField.from_coordinate_groups([first, second], seed=123)
    reordered = MatchedGPField.from_coordinate_groups([second[::-1], first[::-1]], seed=123)
    assert_array_equal(field.latent(first), reordered.latent(first))
    assert_array_equal(field.latent(second), field.latent(second[::-1])[::-1])
    assert field.latent(first)[0] == field.latent(first)[-1]
    assert field.latent(first)[1] == field.latent(second)[1]
    assert len(field.coordinates) == 4
    with pytest.raises(ValueError, match="not registered"):
        field.latent(np.array([[1.0, 2.00000001]]))
    mutable = field.coordinates
    mutable[:] = 100
    assert_array_equal(field.latent(first), reordered.latent(first))


def test_saved_joint_realization_replays_and_preserves_existing_evidence(tmp_path) -> None:
    points = np.array([[-0.0, 0.0], [1.0, 1.0]])
    field = MatchedGPField.from_coordinate_groups([points], seed=27)
    path = tmp_path / "world.npz"
    field.save(path)
    restored = MatchedGPField.load(path)
    assert_array_equal(field.latent(points), restored.latent(points))
    assert field.metadata == restored.metadata
    with pytest.raises(FileExistsError):
        field.save(path)


def test_noise_keys_are_repeatable_independent_of_order_loss_or_other_random_calls() -> None:
    noise = IndexedObservationNoise(seed=82, variance=0.04)
    expected = noise.values([0, 1, 2, 3, 4])
    np.random.default_rng(92).normal(size=200)
    assert_array_equal(noise.values([4, 0, 3]), expected[[4, 0, 3]])
    assert noise.at(3) == noise.at(3)
    assert noise.at(3, robot_id=1) != noise.at(3, robot_id=0)
    assert noise.at(2) != noise.at(3)
    assert IndexedObservationNoise(seed=82, variance=0).at(7) == 0.0
    with pytest.raises(ValueError, match="sample_index"):
        noise.at(-1)


def test_no_latent_jitter_even_for_nearly_identical_coordinates() -> None:
    points = np.array([[0.0, 0.0], [1e-12, 0.0], [10.0, 10.0]])
    field = MatchedGPField.from_coordinate_groups([points], seed=5)
    assert field.metadata["physical_latent_jitter"] == 0.0
    assert field.metadata["factor_covariance_max_abs_error"] < 1e-13
    assert field.metadata["clipping_spectral_bound"] < 1e-13


def test_independent_joint_draws_match_prior_covariance_and_noisy_posterior() -> None:
    points = np.array([[0.0, 0.0], [2.0, 1.0], [7.0, 4.0]])
    training = points[[0, 0, 1]]
    prior = ExactGP(length_scale=3.0, noise_variance=0.2)
    expected_covariance = prior.posterior_covariance(points)
    latent, errors, noise_values = [], [], []
    for draw in range(700):
        field = MatchedGPField.from_coordinate_groups(
            [points], seed=2000 + draw, length_scale=3.0, noise_variance=0.2
        )
        noise = IndexedObservationNoise(6000 + draw, 0.2).values([0, 1, 2])
        gp = ExactGP(length_scale=3.0, noise_variance=0.2)
        gp.update(training, field.latent(training) + noise)
        posterior = gp.predict(points, variance="latent")
        latent.append(field.latent(points))
        errors.append(np.mean((field.latent(points) - posterior.mean) ** 2))
        noise_values.extend(noise)
    assert_allclose(np.cov(np.asarray(latent), rowvar=False), expected_covariance, atol=0.13)
    assert abs(np.mean(noise_values)) < 0.04
    assert abs(np.var(noise_values) - 0.2) < 0.025
    error = np.asarray(errors)
    standard_error = np.std(error, ddof=1) / np.sqrt(len(error))
    assert abs(np.mean(error) - np.mean(posterior.variance)) < 4 * standard_error


@pytest.mark.parametrize("groups", [[], [np.empty((0, 2))], [np.array([[np.nan, 0.0]])]])
def test_invalid_coordinate_unions_fail(groups) -> None:
    with pytest.raises(ValueError):
        MatchedGPField.from_coordinate_groups(groups, seed=3)


def test_union_work_cap_is_explicit() -> None:
    with pytest.raises(ValueError, match="limit is 1"):
        MatchedGPField.from_coordinate_groups(
            [np.array([[0.0, 0.0], [1.0, 1.0]])], seed=3, max_points=1
        )
