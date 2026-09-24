"""Real ROS 2 native control-chain and scalar-topic integration under a gated clock.

No project package is installed here. The host verifies these recorded receipts.
This is not real-time execution, recovery efficacy, or a physical safety test.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float32, String

ROOT = Path("/upstream")
OUT = Path("/evidence")
COMMIT = "79e77cecf28a2ccfeebe5ce8eb3cd0c60c3c5b35"
STEP = 100_000_000
PERIOD = 2_000_000_000
DEADLINE = 20_000_000_000
STARTS = ((2.0, 4.0), (2.0, 10.0))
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
    "field_manager/field_manager/coverage_utils/utils.py":
        "e68b228f1fc9bc9228b58a46d25b552ac175989bb1d1e88281eb7a51212ed430",
    "controller/config/controller.params.yaml":
        "8ba9721576320bc362db4fdbc5e5f1c58e14b52087b8931eac83daa4de163ac7",
    "robot_model/config/robot.params.yaml":
        "7c676c3a05d6f1bb1565ddd8f0ee93e24b55c566821256553dfbea4a0b0fde6a",
    "field_manager/config/central.params.yaml":
        "934ea5dc35c0e27006e0f6045c5f6d94fd1e80939dc4438068db97a99ae75500",
}
# fmt: on


def pinned_hashes():
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PINS}
    if hashes != PINS:
        raise ValueError("Pinned upstream source/config hash mismatch before execution")
    return hashes


def checked_spin(node, processes, predicate, timeout=15.0):
    until = time.monotonic() + timeout
    while True:
        for name, process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"Native process exited: {name} ({process.returncode})")
        if predicate():
            return
        if time.monotonic() >= until:
            raise TimeoutError(
                "Expected ROS topic state did not arrive; inspect retained node logs"
            )
        rclpy.spin_once(node, timeout_sec=0.02)


def settle(node, processes, seconds=0.15):
    until = time.monotonic() + seconds
    checked_spin(node, processes, lambda: time.monotonic() >= until, timeout=seconds + 5.0)


def pose_row(robot, message, received_ns):
    stamp = message.header.stamp
    q = message.pose.orientation
    return {
        "robot": robot,
        "source_acquired_ns": int(stamp.sec) * 10**9 + int(stamp.nanosec),
        "source_received_ns": received_ns,
        "stamp": {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)},
        "xy": [float(message.pose.position.x), float(message.pose.position.y)],
        "yaw": math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z),
        "frame": str(message.header.frame_id),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "ros-control.json"
    if output.exists():
        raise FileExistsError("ROS control evidence already exists")
    data = {
        "schema_version": 1,
        "passed": False,
        "scope": "real_ros_control_chain_clocked_topic_integration",
        "upstream_commit": COMMIT,
        "runtime": {
            "python": platform.python_version(),
            "ros_distro": os.getenv("ROS_DISTRO"),
            "numpy": importlib.metadata.version("numpy"),
            "matplotlib": importlib.metadata.version("matplotlib"),
            "transforms3d": importlib.metadata.version("transforms3d"),
        },
        "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "profile": {"K": 10.0, "delta": 0.2, "speed": 0.26, "dt": 0.1, "r_min": 0.2},
        "mission": {
            "domain_m": [20.0, 14.0],
            "robots": 2,
            "deadline_ns": DEADLINE,
            "period_ns": PERIOD,
            "step_ns": STEP,
            "starts": STARTS,
            "target_mean_variance": 0.1779786077640211,
            "query_shape": [12, 8],
            "length_scale": 3.0,
            "signal_variance": 1.0,
            "gp_assumed_noise_variance": 0.15**2,
            "fixture_sensor_noise": 0.0,
            "field": "sin(x/3)+cos(y/4)",
        },
        "preroll": [],
        "frames": [],
        "receipts": [],
        "process_commands": [],
        "limits": [
            "Actual ROS messages and native callbacks, under a coordinator-gated simulated clock.",
            "No wall-clock timing, recovery, controller gate, full launch, or safety claim.",
            "Native pool, starts, yaw and waypoint source are overridden explicitly.",
            "Scalar values are analytic fixture measurements with zero injected noise.",
            "GP observation-noise variance is a host estimator assumption, not measured noise.",
            "No stop publisher: the clock freezes at deadline and owned processes terminate.",
        ],
    }
    processes, logs = [], []
    node = None
    try:
        data["source_hashes_before"] = pinned_hashes()
        rclpy.init()
        node = Node("gp_control_smoke", parameter_overrides=[Parameter("use_sim_time", value=True)])
        namespace = f"/gp_control_{os.getpid()}"
        data["namespace"] = namespace
        clock_pub = node.create_publisher(Clock, "/clock", 10)
        scalar_topic = f"{namespace}/measurements"
        scalar_pub = node.create_publisher(String, scalar_topic, 10)
        poses, current, angles, commands = {}, {}, {}, {}
        counts = [{"pose": 0, "curr_pose": 0, "target_angle": 0, "cmd_vel": 0} for _ in STARTS]
        subscriptions, segment_pubs = [], []
        origin = None

        def receive_scalar(message):
            receipt = json.loads(message.data)
            receipt["source_received_ns"] = node.get_clock().now().nanoseconds
            if origin is None:
                raise ValueError("Measurement arrived before mission readiness")
            receipt["received_ns"] = receipt["source_received_ns"] - origin
            receipt["wire_payload"] = message.data
            receipt["topic"] = scalar_topic
            data["receipts"].append(receipt)

        subscriptions.append(node.create_subscription(String, scalar_topic, receive_scalar, 10))
        for robot, xy in enumerate(STARTS):
            prefix = f"{namespace}/agent{robot}"

            def receive_pose(message, robot=robot):
                counts[robot]["pose"] += 1
                poses[robot] = pose_row(robot, message, node.get_clock().now().nanoseconds)

            def receive_current(message, robot=robot):
                counts[robot]["curr_pose"] += 1
                current[robot] = [float(message.position.x), float(message.position.y)]

            def receive_angle(message, robot=robot):
                counts[robot]["target_angle"] += 1
                angles[robot] = float(message.data)

            def receive_command(message, robot=robot):
                counts[robot]["cmd_vel"] += 1
                commands[robot] = {
                    "speed": float(message.linear.x),
                    "yaw_rate": float(message.angular.z),
                    "source_received_ns": node.get_clock().now().nanoseconds,
                }

            for message_type, topic, callback in (
                (PoseStamped, "pose", receive_pose),
                (Pose, "curr_pose", receive_current),
                (Float32, "target_angle", receive_angle),
                (Twist, "cmd_vel", receive_command),
            ):
                subscriptions.append(
                    node.create_subscription(message_type, f"{prefix}/{topic}", callback, 10)
                )
            segment_pubs.append(node.create_publisher(PoseArray, f"{prefix}/target_line", 10))
            specs = (
                (
                    "ideal_agent",
                    "robot_model/robot_model/ideal_agent.py",
                    [
                        f"init_position:=[{xy[0]},{xy[1]}]",
                        "init_yaw:=0.0",
                        "dt:=0.1",
                        "r_min:=0.2",
                    ],
                ),
                ("posest2posevel", "robot_model/robot_model/posest2posevel.py", []),
                ("los", "controller/controller/los.py", ["delta:=0.2", f"agent_id:={robot}"]),
                (
                    "angle_fbcontroller",
                    "controller/controller/angle_fbcontroller.py",
                    [
                        "K:=10.0",
                        "init_forward_velocity:=0.26",
                    ],
                ),
            )
            for name, filename, parameters in specs:
                argv = [
                    sys.executable,
                    str(ROOT / filename),
                    "--ros-args",
                    "-r",
                    f"__ns:={prefix}",
                    "-p",
                    "use_sim_time:=true",
                ]
                for parameter in parameters:
                    argv.extend(["-p", parameter])
                label = f"agent{robot}-{name}"
                log = (OUT / f"{label}.log").open("x", encoding="utf-8")
                logs.append(log)
                process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
                processes.append((label, process))
                data["process_commands"].append({"label": label, "argv": argv})

        def discovered():
            return (
                clock_pub.get_subscription_count() >= 9
                and scalar_pub.get_subscription_count() == 1
                and all(pub.get_subscription_count() == 1 for pub in segment_pubs)
                and all(
                    node.count_publishers(f"{namespace}/agent{robot}/{topic}") == 1
                    for robot in range(2)
                    for topic in ("pose", "curr_pose", "target_angle", "cmd_vel")
                )
                and all(
                    node.count_subscribers(f"{namespace}/agent{robot}/{topic}") >= minimum
                    for robot in range(2)
                    for topic, minimum in (
                        ("pose", 2),
                        ("curr_pose", 3),
                        ("target_angle", 2),
                        ("cmd_vel", 2),
                    )
                )
            )

        checked_spin(node, processes, discovered, timeout=60.0)

        def advance(nanos, require_command=False):
            prior = [dict(item) for item in counts]
            message = Clock()
            message.clock.sec, message.clock.nanosec = divmod(nanos, 10**9)
            clock_pub.publish(message)

            def arrived():
                return node.get_clock().now().nanoseconds == nanos and all(
                    robot in poses
                    and poses[robot]["source_acquired_ns"] == nanos
                    and counts[robot]["curr_pose"] > prior[robot]["curr_pose"]
                    and current[robot] == poses[robot]["xy"]
                    and (not require_command or counts[robot]["cmd_vel"] > prior[robot]["cmd_vel"])
                    for robot in range(2)
                )

            checked_spin(node, processes, arrived)
            # Explicit wall-time settling gives native subscribers time to consume
            # their messages; recorded motion independently detects missed commands.
            settle(node, processes, 0.02)
            return {"source_ns": nanos, "poses": [dict(poses[r]) for r in range(2)]}

        data["preroll"].append(advance(STEP))
        settle(node, processes)
        for robot, pub in enumerate(segment_pubs):
            segment = PoseArray()
            for xy in (STARTS[robot], (18.0, STARTS[robot][1])):
                pose = Pose()
                pose.position.x, pose.position.y = xy
                segment.poses.append(pose)
            pub.publish(segment)
        checked_spin(node, processes, lambda: len(angles) == 2)
        settle(node, processes)
        data["preroll"].append(advance(2 * STEP, require_command=True))
        origin = 2 * STEP
        data["mission_origin_ns"] = origin
        data["startup_readiness"] = [dict(item) for item in counts]
        data["preroll_displacement_m"] = [
            [poses[r]["xy"][axis] - STARTS[r][axis] for axis in range(2)] for r in range(2)
        ]
        data["topic_publishers"] = {
            f"{namespace}/agent{robot}/{topic}": [
                {"node_name": info.node_name, "node_namespace": info.node_namespace}
                for info in node.get_publishers_info_by_topic(f"{namespace}/agent{robot}/{topic}")
            ]
            for robot in range(2)
            for topic in ("pose", "curr_pose", "target_angle", "cmd_vel", "target_line")
        }
        for tick in range(DEADLINE // STEP + 1):
            frame = (
                advance(origin + tick * STEP, require_command=True)
                if tick
                else data["preroll"][-1].copy()
            )
            frame["mission_ns"] = tick * STEP
            frame["commands"] = [dict(commands[r]) for r in range(2)]
            data["frames"].append(frame)
            # These horizontal segments remain correct; republish after each new
            # pose so this test also exercises normal LOS guidance refresh.
            for robot, pub in enumerate(segment_pubs):
                segment = PoseArray()
                for xy in (STARTS[robot], (18.0, STARTS[robot][1])):
                    pose = Pose()
                    pose.position.x, pose.position.y = xy
                    segment.poses.append(pose)
                pub.publish(segment)
            if frame["mission_ns"] % PERIOD == 0:
                previous_count = len(data["receipts"])
                for robot in range(2):
                    pose = frame["poses"][robot]
                    x, y = pose["xy"]
                    payload = {
                        "robot": robot,
                        "epoch": frame["mission_ns"] // PERIOD,
                        "source_acquired_ns": pose["source_acquired_ns"],
                        "acquired_ns": pose["source_acquired_ns"] - origin,
                        "xy": pose["xy"],
                        "frame": pose["frame"],
                        "value": math.sin(x / 3.0) + math.cos(y / 4.0),
                    }
                    scalar_pub.publish(String(data=json.dumps(payload, allow_nan=False)))
                checked_spin(
                    node,
                    processes,
                    lambda expected=previous_count + 2: len(data["receipts"]) == expected,
                )
        data["source_hashes_after"] = pinned_hashes()
        data["final_message_counts"] = counts
        data["passed"] = True
    except Exception:
        data["failure"] = traceback.format_exc()
    finally:
        # Only processes started above are terminated. No second cmd_vel publisher
        # is introduced to compete with the native heading controller.
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        data["process_exit_codes_after_cleanup"] = {
            name: process.returncode for name, process in processes
        }
        for log in logs:
            log.close()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        with output.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"passed": data["passed"], "receipts": len(data["receipts"])}))
    return 0 if data["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
