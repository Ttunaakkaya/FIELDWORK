"""Exercise asynchronous delivery through the same seam used by the ROS owner."""

from copy import deepcopy

import pytest

from attain_sampling.integrations.benchmark_async import BenchmarkPlanInbox

INITIAL = [[[0.0, 0.0], [2.0, 0.0]], [[0.0, 3.0], [2.0, 3.0]]]
CHANGED = [[[0.0, 0.0], [0.0, 2.0]], [[0.0, 3.0], [2.0, 3.0]]]


def inbox(budget=1.5):
    return BenchmarkPlanInbox(
        deadline_tick=25,
        sensing_ticks=20,
        dt=0.1,
        budget_seconds=budget,
        initial_paths=INITIAL,
    )


def decision(*, changed=True, warning=True):
    return {
        "warning": warning,
        "changed_robot": 0 if changed else None,
        "chosen_paths": deepcopy(CHANGED if changed else INITIAL),
        # A worker cannot authorize delivery by claiming zero compute time.
        "elapsed_seconds": 0.0,
    }


def test_only_current_request_activates_once_and_routes_are_detached():
    owner = inbox()
    old = owner.begin(tick=0, now=100.0)
    current = owner.begin(tick=1, now=100.1)
    assert current.request_id > old.request_id
    assert current.requested_tick == 1
    assert current.deadline_tick == 25
    assert current.expires_tick == 20
    assert owner.deliver(old.request_id, decision(), current_tick=2, now=100.2).outcome == (
        "stale_request"
    )
    assert owner.pending_request == current
    proposed = decision()
    delivered = owner.deliver(current.request_id, proposed, current_tick=3, now=100.3)
    assert delivered.outcome == "activated"
    assert delivered.elapsed_seconds == pytest.approx(0.2)
    assert delivered.route_version == owner.route_version == 1
    assert owner.pending_request is None
    proposed["chosen_paths"][0][1][1] = 999.0
    assert owner.current_paths[0] == ((0.0, 0.0), (0.0, 2.0))
    assert owner.deliver(current.request_id, decision(), current_tick=4, now=100.4).outcome == (
        "stale_request"
    )
    assert owner.route_version == 1


def test_real_elapsed_budget_and_sensing_or_deadline_expiry_preserve_routes():
    cases = [
        (0, 16, 1.6, "over_budget"),
        (0, 20, 0.4, "expired"),
        (0, 1, 2.0, "expired"),
        (20, 25, 0.1, "expired"),
    ]
    for requested_tick, delivered_tick, elapsed, expected in cases:
        owner = inbox()
        before = owner.current_paths
        request = owner.begin(tick=requested_tick, now=100.0)
        result = owner.deliver(
            request.request_id, decision(), current_tick=delivered_tick, now=100.0 + elapsed
        )
        assert result.outcome == expected
        assert result.elapsed_seconds == pytest.approx(elapsed)
        assert owner.current_paths == before
        assert owner.route_version == 0
        assert owner.pending_request is None


def test_nonwarning_and_unchanged_decisions_keep_routes_without_new_version():
    for changed, warning, expected in [
        (True, False, "target_predicted_met"),
        (False, True, "retained"),
    ]:
        owner = inbox()
        before = owner.current_paths
        request = owner.begin(tick=0, now=100.0)
        result = owner.deliver(
            request.request_id,
            decision(changed=changed, warning=warning),
            current_tick=1,
            now=100.1,
        )
        assert result.outcome == expected
        assert owner.current_paths == before
        assert owner.route_version == 0
        assert owner.pending_request is None


def test_invalid_decision_or_clock_does_not_consume_request_or_change_routes():
    owner = inbox()
    request = owner.begin(tick=3, now=100.0)
    before = owner.current_paths
    malformed = decision()
    malformed["chosen_paths"][1][1][0] = 5.0
    with pytest.raises(ValueError, match="exactly its identified robot"):
        owner.deliver(request.request_id, malformed, current_tick=4, now=100.1)
    with pytest.raises(ValueError, match="backward"):
        owner.deliver(request.request_id, decision(), current_tick=2, now=100.1)
    with pytest.raises(ValueError, match="backward"):
        owner.deliver(request.request_id, decision(), current_tick=4, now=99.0)
    with pytest.raises(ValueError, match="original deadline"):
        owner.begin(tick=25, now=100.1)
    assert owner.pending_request == request
    assert owner.current_paths == before
    assert owner.route_version == 0
    assert owner.deliver(request.request_id, decision(), current_tick=4, now=100.1).outcome == (
        "activated"
    )


def test_adaptive_decision_changes_both_routes_without_a_target_warning():
    owner = BenchmarkPlanInbox(
        deadline_tick=25,
        sensing_ticks=20,
        dt=0.1,
        budget_seconds=1.5,
        initial_paths=INITIAL,
        activation_policy="adaptive",
    )
    request = owner.begin(tick=0, now=100.0)
    routes = [[[0.0, 0.0], [0.0, 2.0]], [[0.0, 3.0], [0.0, 5.0]]]
    plan = {"chosen_paths": routes, "changed_robots": [0, 1], "improvement": 0.02}
    for invalid in (
        {**plan, "changed_robots": [0]},
        {**plan, "improvement": 0.0},
        {**plan, "improvement": float("nan")},
    ):
        with pytest.raises(ValueError):
            owner.deliver(request.request_id, invalid, current_tick=1, now=100.1)
        assert owner.pending_request == request
        assert owner.route_version == 0
    delivered = owner.deliver(request.request_id, plan, current_tick=2, now=100.2)
    assert delivered.outcome == "activated"
    assert delivered.route_version == 1
    assert owner.current_paths == (
        ((0.0, 0.0), (0.0, 2.0)),
        ((0.0, 3.0), (0.0, 5.0)),
    )


def test_adaptive_retention_and_expiry_use_the_original_sensing_clock():
    owner = BenchmarkPlanInbox(
        deadline_tick=25,
        sensing_ticks=20,
        dt=0.1,
        budget_seconds=1.5,
        initial_paths=INITIAL,
        activation_policy="adaptive",
    )
    request = owner.begin(tick=0, now=100.0)
    retained = {"chosen_paths": INITIAL, "changed_robots": [], "improvement": 0.0}
    assert owner.deliver(request.request_id, retained, current_tick=1, now=100.1).outcome == (
        "retained"
    )
    request = owner.begin(tick=1, now=100.1)
    improved = {"chosen_paths": CHANGED, "changed_robots": [0], "improvement": 0.02}
    assert owner.deliver(request.request_id, improved, current_tick=20, now=100.2).outcome == (
        "expired"
    )
    assert owner.route_version == 0
    assert owner.current_paths[0] == ((0.0, 0.0), (2.0, 0.0))
