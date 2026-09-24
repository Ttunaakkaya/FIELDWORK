"""Benchmark measurements enter the real GP through the public receipt boundary."""

import math

import numpy as np
import pytest

from attain_sampling.integrations.benchmark import EpochMeasurementBridge, MeasurementReceipt


def bridge() -> EpochMeasurementBridge:
    return EpochMeasurementBridge(
        robots=2,
        sensing_period_ns=2_000_000_000,
        deadline_ns=4_000_000_000,
        query=np.array([[0.0, 0.0], [1.0, 0.0]]),
        length_scale=1.0,
        signal_variance=1.0,
        noise_variance=1.0,
    )


def test_delayed_receipt_updates_gp_at_acquisition_location_and_keeps_both_stamps():
    mapping = bridge()
    prior = mapping.read()
    assert prior.observation_count == 0
    assert prior.latent_variance == (1.0, 1.0)

    receipt = MeasurementReceipt(0, 0, 500_000_000, (0.0, 0.0), 2.0)
    mapping.ingest(receipt)
    state = mapping.read()
    assert state.observation_count == 1
    assert state.receipts == (receipt,)
    assert state.last_received_ns == 500_000_000
    # Scalar Gaussian conditioning with unit prior and unit observation noise.
    assert state.mean == pytest.approx((1.0, math.exp(-0.5)), abs=1e-9)
    assert state.latent_variance == pytest.approx((0.5, 1 - math.exp(-1) / 2), abs=1e-9)
    assert state.mean_latent_variance == pytest.approx((1.5 - math.exp(-1) / 2) / 2)
    assert state.max_latent_variance == max(state.latent_variance)
    assert prior.observation_count == 0


@pytest.mark.parametrize(
    ("receipt", "reason"),
    [
        (MeasurementReceipt(0, 0, 0, (0.0, 0.0), 8.0), "Duplicate"),
        (MeasurementReceipt(2, 0, 0, (0.0, 0.0), 2.0), "robot"),
        (MeasurementReceipt(True, 0, 0, (0.0, 0.0), 2.0), "robot"),
        (MeasurementReceipt(0, 1, 1, (0.0, 0.0), 2.0), "sensing epoch"),
        (MeasurementReceipt(0, 2_000_000_000, 1, (0.0, 0.0), 2.0), "Receipt"),
        (MeasurementReceipt(0, 2_000_000_000, 4_000_000_001, (0.0, 0.0), 2.0), "Receipt"),
        (MeasurementReceipt(0, -2_000_000_000, 0, (0.0, 0.0), 2.0), "Receipt"),
        (MeasurementReceipt(0, 0.0, 0, (0.0, 0.0), 2.0), "integer"),
        (MeasurementReceipt(0, 0, True, (0.0, 0.0), 2.0), "integer"),
        (MeasurementReceipt(1, 0, 0, (math.nan, 0.0), 2.0), "Finite"),
        (MeasurementReceipt(1, 0, 0, (0.0, 0.0), math.inf), "Finite"),
        (MeasurementReceipt(1, 0, 0, (0.0, 0.0), 2.0, "map"), "frame"),
    ],
)
def test_rejected_receipt_cannot_change_belief_or_consume_another_acquisition(receipt, reason):
    mapping = bridge()
    mapping.ingest(MeasurementReceipt(0, 0, 0, (0.0, 0.0), 2.0))
    before = mapping.read()
    with pytest.raises(ValueError, match=reason):
        mapping.ingest(receipt)
    assert mapping.read() == before
    mapping.ingest(MeasurementReceipt(1, 0, 0, (0.0, 0.0), 2.0))
    assert mapping.read().observation_count == 2


def test_nonfinite_gp_assimilation_does_not_consume_receipt_and_allows_retry():
    mapping = bridge()
    first = MeasurementReceipt(0, 0, 0, (0.0, 0.0), 1.7e308)
    mapping.ingest(first)
    before = mapping.read()
    with pytest.raises(FloatingPointError):
        mapping.ingest(MeasurementReceipt(1, 0, 0, (0.0, 0.0), -1.7e308))
    assert mapping.read() == before
    mapping.ingest(MeasurementReceipt(1, 0, 0, (0.0, 0.0), 0.0))
    assert mapping.read().observation_count == 2
    assert all(math.isfinite(value) for value in mapping.read().mean)


def test_delayed_acquisitions_can_arrive_out_of_order_but_receipt_clock_cannot_go_back():
    mapping = bridge()
    newer = MeasurementReceipt(0, 2_000_000_000, 2_000_000_000, (1.0, 0.0), 0.5)
    older = MeasurementReceipt(1, 0, 3_000_000_000, (0.0, 0.0), 1.0)
    mapping.ingest(newer)
    mapping.ingest(older)
    before = mapping.read()
    assert before.receipts == (newer, older)
    with pytest.raises(ValueError, match="backward"):
        mapping.ingest(MeasurementReceipt(1, 2_000_000_000, 2_500_000_000, (1.0, 0.0), 0.5))
    assert mapping.read() == before
    # The original deadline is inclusive; a missing earlier epoch is never filled implicitly.
    mapping.ingest(MeasurementReceipt(0, 4_000_000_000, 4_000_000_000, (1.0, 0.0), 0.5))
    assert mapping.read().observation_count == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"robots": True},
        {"robots": 2.0},
        {"robots": 0},
        {"sensing_period_ns": 0},
        {"sensing_period_ns": 1.0},
        {"deadline_ns": -1},
        {"deadline_ns": True},
        {"query": np.empty((0, 2))},
        {"query": np.array([[math.nan, 0.0]])},
        {"query": np.array([0.0, 0.0])},
    ],
)
def test_invalid_clock_or_evaluation_grid_is_rejected_at_construction(overrides):
    settings = dict(
        robots=2,
        sensing_period_ns=2_000_000_000,
        deadline_ns=4_000_000_000,
        query=np.array([[0.0, 0.0]]),
        length_scale=1.0,
        signal_variance=1.0,
        noise_variance=1.0,
    )
    with pytest.raises(ValueError):
        EpochMeasurementBridge(**(settings | overrides))


def test_mutable_message_coordinates_cannot_rewrite_accepted_evidence():
    mapping = bridge()
    coordinates = [0.0, 0.0]
    mapping.ingest(MeasurementReceipt(0, 0, 0, coordinates, 2.0))
    before = mapping.read()
    coordinates[0] = 10.0
    assert before.receipts[0].xy == (0.0, 0.0)
    assert mapping.read() == before
