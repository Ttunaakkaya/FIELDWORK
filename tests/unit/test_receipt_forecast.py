"""Receipt forecasts through the public fixed-GP planning interface."""

from copy import deepcopy

import numpy as np
import pytest

from attain_sampling.gp.exact import ExactGP
from attain_sampling.planning.receipt_forecast import forecast_next_receipts


def test_two_possible_receipts_keep_the_no_information_outcome():
    gp = ExactGP(signal_variance=1.0, noise_variance=1.0)
    point = np.array([[0.0, 0.0]])
    result = forecast_next_receipts(gp, point, np.repeat(point, 2, axis=0), received=0, attempted=0)
    # One common unknown receipt probability with a uniform Beta prior.
    # No reading leaves variance 1; one gives 1/2; two give 1/3.
    assert result.subset_weights == pytest.approx((1 / 3, 1 / 6, 1 / 6, 1 / 3))
    assert result.subset_mean_variances == pytest.approx((1, 0.5, 0.5, 1 / 3))
    assert result.expected_mean_variance == pytest.approx(11 / 18)
    assert result.receipt_probability == 0.5


@pytest.mark.parametrize("received,attempted", [(-1, 2), (3, 2), (0, -1), (True, 2), (1, 2.5)])
def test_receipt_forecast_rejects_invalid_history(received, attempted):
    gp = ExactGP()
    point = np.array([[0.0, 0.0]])
    with pytest.raises(ValueError, match="receipt counts"):
        forecast_next_receipts(
            gp, point, np.repeat(point, 2, axis=0), received=received, attempted=attempted
        )


@pytest.mark.parametrize(
    "query,sites",
    [
        (np.empty((0, 2)), np.zeros((2, 2))),
        (np.zeros((1, 2)), np.zeros((1, 2))),
        (np.zeros((1, 2)), np.zeros((3, 2))),
        (np.zeros((1, 2)), np.array([[0.0, 0.0], [np.nan, 1.0]])),
    ],
)
def test_receipt_forecast_requires_query_and_two_finite_sites(query, sites):
    with pytest.raises(ValueError, match="query|next_sites"):
        forecast_next_receipts(ExactGP(), query, sites, received=0, attempted=0)


def test_receipt_forecast_does_not_claim_sparse_pruning_is_label_independent():
    from attain_sampling.gp.sogp import SparseOnlineGP

    point = np.array([[0.0, 0.0]])
    with pytest.raises(TypeError, match="ExactGP"):
        forecast_next_receipts(
            SparseOnlineGP(), point, np.repeat(point, 2, axis=0), received=0, attempted=0
        )


@pytest.mark.parametrize("noise_variance", [0.0, 0.0225])
def test_receipt_subsets_match_real_updates_without_changing_received_belief(noise_variance):
    gp = ExactGP(length_scale=3.0, noise_variance=noise_variance)
    gp.update(np.array([[0.0, 0.0], [1.0, 2.0]]), np.array([3.0, -2.0]))
    query = np.array([[0.5, 0.5], [3.0, 1.0], [2.0, 2.0]])
    sites = np.array([[2.0, 1.0], [2.0, 1.0]])
    before = gp.predict(query, variance="latent")
    result = forecast_next_receipts(gp, query, sites, received=2, attempted=3)
    expected = []
    for subset in ([], [0], [1], [0, 1]):
        branch = deepcopy(gp)
        branch.update(sites[subset], np.array([12.0, -9.0])[subset])
        expected.append(float(np.mean(branch.predict(query, variance="latent").variance)))
    np.testing.assert_allclose(result.subset_mean_variances, expected, rtol=0, atol=1e-11)
    assert result.subset_weights == pytest.approx((0.2, 0.2, 0.2, 0.4))
    assert gp.observation_count == 2
    after = gp.predict(query, variance="latent")
    np.testing.assert_array_equal(after.mean, before.mean)
    np.testing.assert_array_equal(after.variance, before.variance)


def test_receipt_forecast_remains_finite_for_tiny_covariance_units():
    query = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    sites = np.zeros((2, 2))
    ordinary = forecast_next_receipts(
        ExactGP(noise_variance=0), query, sites, received=0, attempted=0
    )
    tiny = forecast_next_receipts(
        ExactGP(signal_variance=1e-310, noise_variance=0), query, sites, received=0, attempted=0
    )
    assert np.isfinite(tiny.expected_mean_variance)
    np.testing.assert_allclose(
        np.array(tiny.subset_mean_variances) / 1e-310,
        ordinary.subset_mean_variances,
        rtol=1e-7,
        atol=1e-9,
    )
