"""Profile-to-ROS contracts checked without a ROS installation or native processes."""

import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def adapter(monkeypatch):
    modules = {
        "rclpy": {},
        "rclpy.node": {"Node": object},
        "rclpy.parameter": {"Parameter": object},
        "geometry_msgs.msg": {
            name: object for name in ("Pose", "PoseArray", "PoseStamped", "Twist")
        },
        "rosgraph_msgs.msg": {"Clock": object},
        "std_msgs.msg": {"String": object},
    }
    for name, values in modules.items():
        stub = ModuleType(name)
        stub.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, stub)
    path = Path(__file__).resolve().parents[2] / "ros" / "ros_recovery.py"
    spec = importlib.util.spec_from_file_location("ros_profile_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile(adapter):
    result = adapter.historical_profile()
    result.update(
        gate={
            "bounds": [-2, 2, -1, 1],
            "min_separation": 0.2,
            "dt": 0.1,
            "r_min": 0.2,
            "max_speed": 0.26,
        },
        initial_positions=[[-1, -0.5], [-1, 0.5]],
        initial_headings=[0.3, -0.4],
        initial_paths=[[[-1, -0.5], [1, -0.5]], [[-1, 0.5], [1, 0.5]]],
        query=[[-1, -0.5], [0, 0], [1, 0.5]],
        motion_holds=[11, 12],
        adaptive_lookahead_epochs=3,
        minimum_improvement=1e-6,
    )
    return result


def test_profile_requires_pinned_native_contract_and_hides_future_inputs(adapter):
    value = profile(adapter)
    adapter.validate_profile(value)
    public = adapter.planner_profile(value)
    assert public["adaptive_lookahead_epochs"] == 3
    assert not {"motion_holds", "field", "seed", "initial_positions"}.intersection(public)
    assert adapter.bridge(value).read().observation_count == 0
    value["gate"]["dt"] = 0.2
    with pytest.raises(ValueError, match="native dt"):
        adapter.validate_profile(value)


def test_profile_bytes_are_hashed_before_reading(adapter, monkeypatch, tmp_path):
    value = profile(adapter)
    content = json.dumps(value).encode()
    path = tmp_path / "mission-profile.json"
    path.write_bytes(content)
    monkeypatch.setattr(adapter, "OUT", tmp_path)
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setenv("EXPECTED_PROFILE_SHA256", digest)
    loaded, actual = adapter.load_profile()
    assert loaded == value
    assert actual == digest
    path.write_bytes(content + b" ")
    with pytest.raises(ValueError, match="profile changed"):
        adapter.load_profile()


def test_worker_uses_profile_grid_gate_and_adaptive_horizon(adapter, monkeypatch):
    @dataclass
    class Decision:
        selected: bool = True

    calls = []

    def plan(*args, **kwargs):
        calls.append((args, kwargs))
        return Decision()

    monkeypatch.setattr(adapter, "plan_benchmark_adaptive", plan)
    value = profile(adapter)
    result = adapter.compute_plan(
        {
            "receipts": [],
            "method": "native_adaptive",
            "request_id": 4,
            "tick": 20,
            "positions": value["initial_positions"],
            "headings": value["initial_headings"],
            "paths": value["initial_paths"],
        },
        0,
        adapter.planner_profile(value),
    )
    assert result["request_id"] == 4
    assert calls[0][0][1] == value["query"]
    assert calls[0][1]["lookahead_epochs"] == 3
    assert calls[0][1]["minimum_improvement"] == 1e-6
    assert calls[0][1]["settings"].bounds == (-2, 2, -1, 1)
    assert "target" not in calls[0][1]


def test_external_hold_names_ending_tick_and_holds_both_robots(adapter, monkeypatch):
    value = profile(adapter)
    node = object.__new__(adapter.RecoveryAdapter)
    node.tick = 10
    node.motion_holds = frozenset(value["motion_holds"])
    node.gate = adapter.BenchmarkGateSettings(**value["gate"])
    node.poses = {
        r: {"xy": xy, "yaw": value["initial_headings"][r]}
        for r, xy in enumerate(value["initial_positions"])
    }
    node.proposals = {}
    node.inbox = SimpleNamespace(current_paths=value["initial_paths"], route_version=0)
    node.future = None
    commands = []
    node.commands = [SimpleNamespace(publish=commands.append) for _ in range(2)]
    monkeypatch.setattr(
        adapter,
        "Twist",
        lambda: SimpleNamespace(linear=SimpleNamespace(), angular=SimpleNamespace()),
    )
    frame = node.command_at_cutoff()
    assert frame["tick"] == 11
    assert frame["reason"] == "external_motion_hold"
    np.testing.assert_equal(frame["gate"]["predicted_positions"], value["initial_positions"])
    assert [(c.linear.x, c.angular.z) for c in commands] == [(0, 0), (0, 0)]


def test_native_launch_honors_profile_headings(adapter, monkeypatch, tmp_path):
    value = profile(adapter)
    data = {"profile": value, "process_commands": []}
    monkeypatch.setattr(adapter, "OUT", tmp_path)
    monkeypatch.setattr(adapter.subprocess, "Popen", lambda *args, **kwargs: object())
    logs = []
    try:
        adapter.launch(SimpleNamespace(prefix="/contract"), data, [], logs)
    finally:
        for log in logs:
            log.close()
    agents = [row for row in data["process_commands"] if row["label"].endswith("ideal_agent")]
    assert "init_yaw:=0.3" in agents[0]["argv"]
    assert "init_yaw:=-0.4" in agents[1]["argv"]
    assert "init_position:=[-1, -0.5]" in agents[0]["argv"]
