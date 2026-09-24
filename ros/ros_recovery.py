"""Wall-paced ROS recovery with an asynchronous, isolated GP planning process.

The adapter exclusively owns cmd_vel. Unmodified native nodes run in ROS Humble;
an explicit feedback-pose relay refreshes the native heading controller after LOS
updates. Twist has no source stamp: admission checks receipt age and equivalence
to the current stamped pose/active line, not fictional causal message metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

from attain_sampling.control.benchmark_gate import BenchmarkGateSettings, gate_benchmark_step
from attain_sampling.control.benchmark_routes import native_route_step
from attain_sampling.integrations.benchmark import EpochMeasurementBridge, MeasurementReceipt
from attain_sampling.integrations.benchmark_async import BenchmarkPlanInbox
from attain_sampling.planning.benchmark_adaptive import plan_benchmark_adaptive
from attain_sampling.planning.benchmark_recovery import plan_benchmark_recovery
from attain_sampling.sim.benchmark_profile import benchmark_field

OUT = Path("/evidence")
ROOT = Path("/upstream")
STEP_NS = 100_000_000
DEADLINE_TICK = 200
SENSING_TICKS = 20
ORIGIN_NS = 2 * STEP_NS
TARGET = 0.1779786077640211
STARTS = ((2.0, 4.0), (2.0, 10.0))
LINES = (((2.0, 4.0), (18.0, 4.0)), ((2.0, 10.0), (18.0, 10.0)))
GATE = BenchmarkGateSettings((0.0, 20.0, 0.0, 14.0), 1.0)
HEADINGS = (0.0, 0.0)
PROPOSAL_TTL_S = 0.15
COMMAND_LEAD_S = 0.02
# The same literal source pins as the previously executed native ROS fixture.
# fmt: off
PINS = {
    "robot_model/robot_model/ideal_agent.py":
        "51ed5a7c800c12630807b6f5186f309b1010625ee9e35718b7ee58a3542d84fd",
    "robot_model/robot_model/posest2posevel.py":
        "9d8b080d88c426906404c9ed71ffa006bb9a42b13c00ee2af7eb2884404774cf",
    "controller/controller/los.py":
        "999bf8adec072a5f33d33d02b59f742a6dff5fc287646415989090fad6a6c147",
    "controller/controller/angle_fbcontroller.py":
        "618f209f666c17058a2fb8a96f685a6f098b5f4724ea14b309da3ebcea3bf843",
}
# fmt: on


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_sources():
    manifest_path = Path("/checks/source-manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    require(
        hashlib.sha256(manifest_bytes).hexdigest() == os.environ["EXPECTED_SOURCE_MANIFEST_SHA256"],
        "Source manifest mismatch",
    )
    files = json.loads(manifest_bytes.decode("utf-8-sig"))["files"]
    for name, expected in files.items():
        require(
            hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected,
            f"Staged source changed: {name}",
        )
    for name, expected in PINS.items():
        require(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
            f"Native source changed: {name}",
        )
    return files


def query_points():
    xx, yy = np.meshgrid(np.linspace(0, 20, 12), np.linspace(0, 14, 8))
    return np.column_stack((xx.ravel(), yy.ravel()))


def historical_profile():
    """Keep the previously executed fixture available without silently rescaling it."""
    return {
        "profile_id": "historical_native_development_fixture",
        "gate": asdict(GATE),
        "deadline_ticks": DEADLINE_TICK,
        "sensing_ticks": SENSING_TICKS,
        "target": TARGET,
        "length_scale": 3.0,
        "signal_variance": 1.0,
        "noise_variance": 0.0225,
        "query": query_points().tolist(),
        "initial_positions": STARTS,
        "initial_headings": HEADINGS,
        "initial_paths": LINES,
        "seed": 7,
        "motion_holds": [],
        "planning_budget_s": 1.9,
        "added_latency_s": 0.0,
        "adaptive_lookahead_epochs": 1,
        "field": {
            "offset": [0.0, 0.0],
            "components": [[1, 1 / 3, 0, 0], [1, 0, 1 / 4, math.pi / 2]],
        },
    }


def load_profile():
    expected = os.environ.get("EXPECTED_PROFILE_SHA256", "")
    if not expected:
        return historical_profile(), None
    content = (OUT / "mission-profile.json").read_bytes()
    require(hashlib.sha256(content).hexdigest() == expected, "Mission profile changed")
    profile = json.loads(content.decode("utf-8-sig"))
    validate_profile(profile)
    return profile, expected


def validate_profile(profile):
    """Reject profiles that do not match this pinned two-robot native ROS fixture."""
    gate = BenchmarkGateSettings(**profile["gate"])
    require(
        gate.dt == 0.1 and gate.r_min == 0.2 and gate.max_speed == 0.26,
        "ROS profile must retain native dt=0.1, r_min=0.2 and speed=0.26",
    )
    require(
        profile["deadline_ticks"] == 200 and profile["sensing_ticks"] == 20,
        "ROS profile must retain the original 200 ticks and 20-tick sensing cadence",
    )
    require(np.asarray(profile["initial_positions"]).shape == (2, 2), "Profile needs two robots")
    native_route_step(
        profile["initial_positions"],
        profile["initial_headings"],
        profile["initial_paths"],
        gate,
        hold=True,
    )
    holds = profile.get("motion_holds", [])
    require(
        all(type(t) is int and 1 <= t <= 200 for t in holds),
        "Motion holds must name ending ticks in 1..200",
    )
    require(not profile.get("measurement_losses"), "Measurement loss is outside this ROS study")
    for name in ("target", "planning_budget_s", "added_latency_s", "minimum_improvement"):
        if name == "minimum_improvement" and name not in profile:
            continue
        value = profile[name]
        require(
            not isinstance(value, bool) and math.isfinite(value) and value >= 0,
            f"Invalid profile {name}",
        )
    require(type(profile["seed"]) is int and profile["seed"] >= 0, "Invalid profile seed")
    require(
        type(profile["adaptive_lookahead_epochs"]) is int
        and profile["adaptive_lookahead_epochs"] >= 1,
        "Invalid adaptive lookahead",
    )
    bridge(profile).read()
    values = benchmark_field(np.asarray(profile["query"], dtype=float), profile["field"])
    require(np.all(np.isfinite(values)), "Invalid profile field")


def bridge(profile):
    return EpochMeasurementBridge(
        robots=2,
        sensing_period_ns=profile["sensing_ticks"] * STEP_NS,
        deadline_ns=profile["deadline_ticks"] * STEP_NS,
        query=profile["query"],
        length_scale=profile["length_scale"],
        signal_variance=profile["signal_variance"],
        noise_variance=profile["noise_variance"],
    )


def planner_profile(profile):
    """The planning process receives no future disturbance schedule or true field."""
    return {
        name: profile[name]
        for name in (
            "gate",
            "deadline_ticks",
            "sensing_ticks",
            "target",
            "length_scale",
            "signal_variance",
            "noise_variance",
            "query",
            "adaptive_lookahead_epochs",
            "minimum_improvement",
        )
        if name in profile
    }


def warm_worker(profile):
    check_sources()
    bridge(profile).read()
    return os.getpid()


def compute_plan(snapshot, extra_delay_s, profile):
    """Only received observations and public state cross into the planner process."""
    started = time.monotonic()
    belief = bridge(profile)
    for raw in snapshot["receipts"]:
        belief.ingest(MeasurementReceipt(**raw))
    method = snapshot["method"]
    require(method in ("native_recovery", "native_adaptive"), "Unknown benchmark method")
    planner = plan_benchmark_adaptive if method == "native_adaptive" else plan_benchmark_recovery
    target_arguments = (
        {"lookahead_epochs": profile["adaptive_lookahead_epochs"]}
        if method == "native_adaptive"
        else {"target": profile["target"]}
    )
    if "minimum_improvement" in profile:
        target_arguments["minimum_improvement"] = profile["minimum_improvement"]
    decision = planner(
        belief.copy_belief(),
        profile["query"],
        snapshot["positions"],
        snapshot["headings"],
        snapshot["paths"],
        current_tick=snapshot["tick"],
        deadline_tick=profile["deadline_ticks"],
        sensing_ticks=profile["sensing_ticks"],
        settings=BenchmarkGateSettings(**profile["gate"]),
        **target_arguments,
    )
    compute_s = time.monotonic() - started
    if extra_delay_s:
        time.sleep(extra_delay_s)
    return {
        "request_id": snapshot["request_id"],
        "decision": asdict(decision),
        "compute_s": compute_s,
        "extra_delay_s": extra_delay_s,
    }


class RecoveryAdapter(Node):
    def __init__(self, data, executor, extra_delay, stale_start, stale_ticks):
        super().__init__("gp_recovery", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.data, self.planner_pool = data, executor
        self.profile = data["profile"]
        self.gate = BenchmarkGateSettings(**self.profile["gate"])
        self.motion_holds = frozenset(self.profile.get("motion_holds", []))
        self.extra_delay, self.stale_start, self.stale_ticks = extra_delay, stale_start, stale_ticks
        self.prefix = f"/gp_recovery_{os.getpid()}"
        self.tick = 0
        self.started = False
        self.poses, self.proposals = {}, {}
        self.samples_sent = set()
        self.received_keys = set()
        self.belief = bridge(self.profile)
        self.inbox = BenchmarkPlanInbox(
            deadline_tick=DEADLINE_TICK,
            sensing_ticks=SENSING_TICKS,
            dt=0.1,
            budget_seconds=self.profile["planning_budget_s"],
            initial_paths=self.profile["initial_paths"],
            activation_policy="adaptive" if data["method"] == "native_adaptive" else "warning",
        )
        self.future = None
        self.request = None
        self.requested_epochs = set()
        self.noise = np.random.default_rng(self.profile["seed"]).normal(
            0, math.sqrt(self.profile["noise_variance"]), (11, 2)
        )
        self.targets, self.feedback, self.commands, self.sensors = [], [], [], []
        self.subscriptions_owned = []
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        for robot in range(2):
            address = f"{self.prefix}/agent{robot}"
            self.targets.append(self.create_publisher(PoseArray, address + "/target_line", 10))
            self.feedback.append(self.create_publisher(Pose, address + "/gate_feedback_pose", 10))
            self.commands.append(self.create_publisher(Twist, address + "/cmd_vel", 10))
            self.sensors.append(self.create_publisher(String, address + "/field_sample", 10))
            self.subscriptions_owned.extend(
                [
                    self.create_subscription(
                        PoseStamped,
                        address + "/pose",
                        lambda msg, r=robot: self.receive_pose(r, msg),
                        10,
                    ),
                    self.create_subscription(
                        Twist,
                        address + "/proposed_cmd_vel",
                        lambda msg, r=robot: self.receive_proposal(r, msg),
                        10,
                    ),
                    self.create_subscription(
                        String,
                        address + "/field_sample",
                        lambda msg, r=robot: self.receive_sample(r, msg),
                        10,
                    ),
                ]
            )

    def publish_clock(self, nanos):
        message = Clock()
        message.clock.sec, message.clock.nanosec = divmod(nanos, 10**9)
        self.clock_pub.publish(message)

    def receive_pose(self, robot, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        previous = self.poses.get(robot)
        if previous is not None and stamp <= previous["source_ns"]:
            return
        require(msg.header.frame_id == "world", "Unexpected pose frame")
        q = msg.pose.orientation
        pose = {
            "robot": robot,
            "source_ns": stamp,
            "xy": [float(msg.pose.position.x), float(msg.pose.position.y)],
            "yaw": math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z),
            "received_at": time.monotonic(),
            "message": msg.pose,
        }
        self.poses[robot] = pose
        if self.started:
            self.emit_sample(robot, pose)

    def emit_sample(self, robot, pose):
        acquired = pose["source_ns"] - ORIGIN_NS
        if not 0 <= acquired <= DEADLINE_TICK * STEP_NS or acquired % (SENSING_TICKS * STEP_NS):
            return
        key = (robot, acquired)
        if key in self.samples_sent:
            return
        self.samples_sent.add(key)
        x, y = pose["xy"]
        value = (
            benchmark_field(np.array([[x, y]]), self.profile["field"])[0]
            + self.noise[acquired // (SENSING_TICKS * STEP_NS), robot]
        )
        payload = {
            "robot": robot,
            "acquired_ns": acquired,
            "xy": [x, y],
            "value": value,
            "frame": "world",
        }
        message = String()
        message.data = json.dumps(payload, allow_nan=False)
        self.sensors[robot].publish(message)

    def receive_sample(self, robot, msg):
        payload = json.loads(msg.data)
        require(payload["robot"] == robot, "Scalar topic robot mismatch")
        # This adapter is the /clock producer. Use its last published mission
        # tick, so callback ordering of its own /clock subscription cannot stamp
        # a receipt before acquisition. Record that subscriber clock separately.
        received = self.tick * STEP_NS
        receipt = MeasurementReceipt(**payload, received_ns=received)
        self.belief.ingest(receipt)
        self.received_keys.add((robot, payload["acquired_ns"]))
        received_at = time.monotonic()
        wall_origin = self.data.get("wall_origin")
        self.data["sample_wall_receipts"].append(
            {
                "robot": robot,
                "acquired_ns": payload["acquired_ns"],
                "received_at": received_at,
                "received_ns": received,
                "subscriber_clock_ns": self.get_clock().now().nanoseconds - ORIGIN_NS,
                "receipt_lag_s": (
                    None
                    if wall_origin is None
                    else received_at - wall_origin - payload["acquired_ns"] / 1e9
                ),
            }
        )

    def receive_proposal(self, robot, msg):
        if self.started and self.stale_start <= self.tick < self.stale_start + self.stale_ticks:
            self.data["suppressed_proposal_callbacks"] += 1
            return
        self.proposals[robot] = {
            "twist": [float(msg.linear.x), float(msg.angular.z)],
            "received_at": time.monotonic(),
        }

    def aligned_poses(self, tick=None):
        tick = self.tick if tick is None else tick
        return all(
            r in self.poses and self.poses[r]["source_ns"] == ORIGIN_NS + tick * STEP_NS
            for r in range(2)
        )

    def refresh_feedback(self):
        # Explicit adapter topology: native converter still feeds LOS, while the
        # controller receives repeated *actual* poses from this exclusive relay.
        if not self.aligned_poses():
            return
        for robot in range(2):
            segment = PoseArray()
            for x, y in self.inbox.current_paths[robot]:
                pose = Pose()
                pose.position.x, pose.position.y = x, y
                segment.poses.append(pose)
            self.targets[robot].publish(segment)
            self.feedback[robot].publish(self.poses[robot]["message"])

    def poll_planner(self):
        if self.data["method"] == "fixed_route":
            return
        if self.future is not None and self.future.done():
            result = self.future.result()
            delivery = self.inbox.deliver(
                result["request_id"],
                result["decision"],
                current_tick=self.tick,
                now=time.monotonic(),
            )
            self.data["decisions"].append(
                {"request": asdict(self.request), "delivery": asdict(delivery), **result}
            )
            if delivery.outcome == "activated":
                self.proposals.clear()
            self.future = self.request = None
        if (
            self.future is not None
            or self.tick >= DEADLINE_TICK
            or self.tick % SENSING_TICKS
            or self.tick in self.requested_epochs
            or not self.aligned_poses()
            or not all((r, self.tick * STEP_NS) in self.received_keys for r in range(2))
        ):
            return
        self.request = self.inbox.begin(tick=self.tick, now=time.monotonic())
        self.requested_epochs.add(self.tick)
        snapshot = {
            "method": self.data["method"],
            "request_id": self.request.request_id,
            "tick": self.tick,
            "positions": [self.poses[r]["xy"] for r in range(2)],
            "headings": [self.poses[r]["yaw"] for r in range(2)],
            "paths": self.inbox.current_paths,
            "receipts": [asdict(row) for row in self.belief.read().receipts],
        }
        self.future = self.planner_pool.submit(
            compute_plan, snapshot, self.extra_delay, planner_profile(self.profile)
        )

    def command_at_cutoff(self):
        now = time.monotonic()
        require(len(self.poses) == 2, "No feasible observed pose for a command gate")
        positions = [self.poses[r]["xy"] for r in range(2)]
        headings = [self.poses[r]["yaw"] for r in range(2)]
        reason = None
        if self.tick + 1 in self.motion_holds:
            reason = "external_motion_hold"
        elif not self.aligned_poses():
            reason = "stale_pose"
        elif any(r not in self.proposals for r in range(2)):
            reason = "missing_proposal"
        elif any(now - self.proposals[r]["received_at"] > PROPOSAL_TTL_S for r in range(2)):
            reason = "stale_proposal"
        elif any(self.proposals[r]["received_at"] < self.poses[r]["received_at"] for r in range(2)):
            reason = "proposal_precedes_pose"
        if reason is None:
            expected = native_route_step(positions, headings, self.inbox.current_paths, self.gate)
            actual = gate_benchmark_step(
                positions, headings, [self.proposals[r]["twist"] for r in range(2)], self.gate
            )
            if not np.allclose(
                actual.applied_commands, expected.applied_commands, atol=1e-5, rtol=0
            ):
                reason = "proposal_mismatch"
        if reason is not None:
            actual = gate_benchmark_step(
                positions, headings, np.zeros((2, 2)), self.gate, hold=True
            )
        else:
            reason = actual.reason
        for publisher, command in zip(self.commands, actual.applied_commands, strict=True):
            msg = Twist()
            msg.linear.x, msg.angular.z = command
            publisher.publish(msg)
        return {
            "tick": self.tick + 1,
            "cutoff_at": now,
            "reason": reason,
            "route_version": self.inbox.route_version,
            "paths": self.inbox.current_paths,
            "poses_before": [
                {k: v for k, v in self.poses[r].items() if k != "message"} for r in range(2)
            ],
            "proposals": [self.proposals.get(r) for r in range(2)],
            "planning_pending": self.future is not None,
            "gate": asdict(actual),
        }

    def stop(self):
        for publisher in self.commands:
            publisher.publish(Twist())


def spin_until(node, processes, predicate, timeout=15):
    until = time.monotonic() + timeout
    while not predicate():
        require(all(p.poll() is None for _, p in processes), "Native ROS process exited")
        if time.monotonic() >= until:
            raise TimeoutError("ROS startup/finalization timed out")
        rclpy.spin_once(node, timeout_sec=0.005)


def launch(node, data, processes, logs):
    for robot, xy in enumerate(data["profile"]["initial_positions"]):
        namespace = f"{node.prefix}/agent{robot}"
        specs = (
            (
                "robot_model",
                "ideal_agent",
                [
                    f"init_position:=[{xy[0]}, {xy[1]}]",
                    f"init_yaw:={float(data['profile']['initial_headings'][robot])}",
                    "dt:=0.1",
                    "r_min:=0.2",
                ],
                [],
            ),
            ("robot_model", "posest2posevel", [], []),
            ("controller", "los", ["delta:=0.2", f"agent_id:={robot}"], []),
            (
                "controller",
                "angle_fbcontroller",
                ["K:=10.0", "init_forward_velocity:=0.26"],
                ["cmd_vel:=proposed_cmd_vel", "curr_pose:=gate_feedback_pose"],
            ),
        )
        for package, name, parameters, remaps in specs:
            argv = [
                sys.executable,
                "-c",
                f"from {package}.{name} import main; main()",
                "--ros-args",
                "-r",
                f"__ns:={namespace}",
                "-p",
                "use_sim_time:=true",
            ]
            for parameter in parameters:
                argv.extend(["-p", parameter])
            for remap in remaps:
                argv.extend(["-r", remap])
            label = f"agent{robot}-{name}"
            log = (OUT / f"{label}.log").open("x", encoding="utf-8")
            logs.append(log)
            environment = dict(os.environ)
            environment["PYTHONPATH"] = ":".join(
                (
                    str(ROOT / package),
                    str(ROOT / "field_manager"),
                    environment.get("PYTHONPATH", ""),
                )
            )
            processes.append(
                (
                    label,
                    subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=environment),
                )
            )
            data["process_commands"].append({"label": label, "argv": argv})


def owners(node):
    result = {}
    for robot in range(2):
        for topic, owner in (
            ("cmd_vel", "gp_recovery"),
            ("target_line", "gp_recovery"),
            ("gate_feedback_pose", "gp_recovery"),
            ("proposed_cmd_vel", "angle_fbcontroller"),
        ):
            name = f"{node.prefix}/agent{robot}/{topic}"
            observed = node.get_publishers_info_by_topic(name)
            require(
                len(observed) == 1 and observed[0].node_name == owner,
                f"Wrong/excess publisher on {name}",
            )
            result[name] = owner
    return result


def verify_frame(node, frame):
    require(node.aligned_poses(frame["tick"]), "Pose epoch missing after commanded step")
    frame["poses_after"] = [
        {k: v for k, v in node.poses[r].items() if k != "message"} for r in range(2)
    ]
    errors = []
    for robot in range(2):
        before, after = frame["poses_before"][robot], frame["poses_after"][robot]
        v, w = frame["gate"]["applied_commands"][robot]
        expected = np.asarray(before["xy"]) + 0.1 * v * np.array(
            [math.cos(before["yaw"]), math.sin(before["yaw"])]
        )
        errors.extend(abs(np.asarray(after["xy"]) - expected))
        yaw_error = (after["yaw"] - before["yaw"] - 0.1 * w + math.pi) % (2 * math.pi) - math.pi
        errors.append(abs(yaw_error))
    frame["maximum_motion_error"] = float(max(errors))
    require(max(errors) < 1e-8, "Actual native motion did not match admitted command")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "ros-recovery.json"
    require(not destination.exists(), "Runtime evidence already exists")
    profile, profile_hash = load_profile()
    extra_delay = float(os.environ.get("RECOVERY_EXTRA_DELAY_S", "0")) + profile["added_latency_s"]
    stale_start = int(os.environ.get("RECOVERY_STALE_START_TICK", "60"))
    stale_ticks = int(os.environ.get("RECOVERY_STALE_TICKS", "0"))
    method = os.environ.get("BENCHMARK_METHOD", "native_recovery")
    require(
        method in ("fixed_route", "native_recovery", "native_adaptive"), "Unknown benchmark method"
    )
    require(
        math.isfinite(extra_delay) and extra_delay >= 0 and stale_start >= 0 and stale_ticks >= 0,
        "Invalid runtime diagnostic settings",
    )
    data = {
        "schema_version": 2,
        "passed": False,
        "scope": f"wall_paced_ros_{method}_with_async_planning",
        "method": method,
        "upstream_commit": "79e77cecf28a2ccfeebe5ce8eb3cd0c60c3c5b35",
        "profile": profile,
        "profile_sha256": profile_hash,
        "diagnostics": {
            "extra_delay_s": extra_delay,
            "stale_start_tick": stale_start,
            "stale_ticks": stale_ticks,
        },
        "frames": [],
        "decisions": [],
        "sample_wall_receipts": [],
        "process_commands": [],
        "suppressed_proposal_callbacks": 0,
        "limits": [
            "Development integration, not a held-out recovery benefit or physical safety claim.",
            "The clock advances at fixed wall deadlines while planning runs in a separate process.",
            "Unstamped Twist uses receipt freshness and command equivalence; "
            "no source-generation stamp is invented.",
            "Adapter relays actual stamped poses to native controller's remapped feedback input.",
            "The isolated subset executes under Python3.10; full project remains Python3.11.",
            "Recovery forecasts the deadline; adaptive planning uses the declared lookahead. "
            "Both assume immediate route activation and future receipts, without delay guarantees.",
            "Final-epoch sensor callbacks drain within a three-second finalization bound after "
            "motion ends; wall receipt lag is reported. "
            "This is not a hard wall-time receipt deadline.",
        ],
    }
    node, executor, processes, logs = None, None, [], []
    try:
        data["source_hashes"] = check_sources()
        executor = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
        data["planner_pid"] = executor.submit(warm_worker, planner_profile(profile)).result(
            timeout=30
        )
        rclpy.init()
        node = RecoveryAdapter(data, executor, extra_delay, stale_start, stale_ticks)
        launch(node, data, processes, logs)
        spin_until(
            node,
            processes,
            lambda: (
                node.clock_pub.get_subscription_count() >= 9
                and all(
                    node.count_publishers(f"{node.prefix}/agent{r}/proposed_cmd_vel") == 1
                    and node.targets[r].get_subscription_count() >= 1
                    and node.feedback[r].get_subscription_count() >= 1
                    and node.commands[r].get_subscription_count() >= 1
                    for r in range(2)
                )
            ),
            timeout=60,
        )
        data["publisher_ownership_before"] = owners(node)
        for stamp in (STEP_NS, ORIGIN_NS):
            node.publish_clock(stamp)
            spin_until(
                node,
                processes,
                lambda stamp=stamp: (
                    len(node.poses) == 2
                    and all(p["source_ns"] == stamp for p in node.poses.values())
                    and node.get_clock().now().nanoseconds == stamp
                ),
            )
        require(
            all(
                np.allclose(
                    node.poses[r]["xy"], profile["initial_positions"][r], atol=1e-12, rtol=0
                )
                and abs(
                    (node.poses[r]["yaw"] - profile["initial_headings"][r] + math.pi)
                    % (2 * math.pi)
                    - math.pi
                )
                < 1e-12
                for r in range(2)
            ),
            "Premission motion",
        )
        node.started = True
        for r in range(2):
            node.emit_sample(r, node.poses[r])
        spin_until(node, processes, lambda: len(node.received_keys) == 2)
        wall_origin = time.monotonic()
        data["wall_origin"] = wall_origin
        data["mission_origin_ns"] = ORIGIN_NS
        last_refresh = 0.0
        for tick in range(DEADLINE_TICK):
            node.tick = tick
            deadline = wall_origin + (tick + 1) * 0.1
            cutoff = deadline - COMMAND_LEAD_S
            require(time.monotonic() < cutoff, "Missed command cutoff; refusing catch-up")
            while time.monotonic() < cutoff:
                rclpy.spin_once(node, timeout_sec=min(0.001, max(0, cutoff - time.monotonic())))
                node.poll_planner()
                if time.monotonic() - last_refresh >= 0.01:
                    node.refresh_feedback()
                    last_refresh = time.monotonic()
            require(all(p.poll() is None for _, p in processes), "Native ROS process exited")
            if tick:
                verify_frame(node, data["frames"][-1])
            frame = node.command_at_cutoff()
            data["frames"].append(frame)
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=min(0.001, max(0, deadline - time.monotonic())))
            lateness = time.monotonic() - deadline
            require(lateness < 0.1, "Wall scheduler overrun; refusing a timer catch-up burst")
            frame["clock_lateness_s"] = lateness
            frame["clock_published_at"] = time.monotonic()
            node.tick = tick + 1
            node.publish_clock(ORIGIN_NS + (tick + 1) * STEP_NS)
        spin_until(
            node,
            processes,
            lambda: node.aligned_poses(DEADLINE_TICK) and len(node.received_keys) == 22,
            timeout=3,
        )
        verify_frame(node, data["frames"][-1])
        node.stop()
        if node.future is not None:
            node.future.result(timeout=10)
            node.poll_planner()
        data["publisher_ownership_after"] = owners(node)
        belief = node.belief.read()
        data["receipts"] = [asdict(row) for row in belief.receipts]
        query = np.asarray(profile["query"], dtype=float)
        truth = benchmark_field(query, profile["field"])
        receipt_lags = [
            r["receipt_lag_s"]
            for r in data["sample_wall_receipts"]
            if r["receipt_lag_s"] is not None
        ]
        final_receipt_lags = [
            r["receipt_lag_s"]
            for r in data["sample_wall_receipts"]
            if r["acquired_ns"] == DEADLINE_TICK * STEP_NS
        ]
        data["summary"] = {
            "frames": len(data["frames"]),
            "receipt_count": belief.observation_count,
            "mean_variance": belief.mean_latent_variance,
            "max_variance": belief.max_latent_variance,
            "map_rmse": float(np.sqrt(np.mean((np.asarray(belief.mean) - truth) ** 2))),
            "target_met": belief.mean_latent_variance <= profile["target"],
            "activated_plans": sum(
                d["delivery"]["outcome"] == "activated" for d in data["decisions"]
            ),
            "expired_plans": sum(d["delivery"]["outcome"] == "expired" for d in data["decisions"]),
            "freshness_holds": sum(
                f["reason"]
                in (
                    "stale_pose",
                    "missing_proposal",
                    "stale_proposal",
                    "proposal_precedes_pose",
                    "proposal_mismatch",
                )
                for f in data["frames"]
            ),
            "ticks_while_planning": sum(f["planning_pending"] for f in data["frames"]),
            "external_motion_holds": sum(
                f["reason"] == "external_motion_hold" for f in data["frames"]
            ),
            "maximum_receipt_lag_s": max(receipt_lags),
            "maximum_final_receipt_lag_s": max(final_receipt_lags),
            "maximum_motion_error": max(f["maximum_motion_error"] for f in data["frames"]),
            "maximum_clock_lateness_s": max(f["clock_lateness_s"] for f in data["frames"]),
        }
        require(check_sources() == data["source_hashes"], "Source drift")
        require(load_profile()[1] == profile_hash, "Profile drift")
        data["passed"] = True
    except BaseException:
        data["failure"] = traceback.format_exc()
    finally:
        if node is not None:
            node.stop()
            data.setdefault("receipts", [asdict(row) for row in node.belief.read().receipts])
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(
        json.dumps(
            {
                "passed": data["passed"],
                "frames": len(data["frames"]),
                "summary": data.get("summary"),
                "failure": data.get("failure"),
            }
        )
    )
    return 0 if data["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
