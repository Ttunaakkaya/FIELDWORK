"""Real ROS transport smoke with pinned, unmodified upstream IdealAgent processes.

Clock-gated callbacks isolate interface behavior. This is not a real-time delay
study, full benchmark launch, GP recovery experiment, or physical safety claim.
"""

import hashlib
import json
import math
import os
import platform
import subprocess
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import rclpy
from bridge import PoseReceipt, SampleLedger
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from rosgraph_msgs.msg import Clock

OUT = Path("/evidence")
SOURCE = Path("/ws/src/robot_model/robot_model/ideal_agent.py")
SOURCE_PIN = "51ed5a7c800c12630807b6f5186f309b1010625ee9e35718b7ee58a3542d84fd"


def spin_until(node, predicate, timeout=10.0, processes=()):
    end = time.monotonic() + timeout
    while not predicate():
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(
                    f"ROS child exited with code {process.returncode}; see agent logs"
                )
        if time.monotonic() >= end:
            raise TimeoutError("Expected ROS topic state did not arrive")
        rclpy.spin_once(node, timeout_sec=0.05)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "ros-smoke.json"
    assert not output.exists(), "Evidence is written once"
    data = {
        "passed": False,
        "scope": __doc__,
        "upstream_commit": "79e77cecf28a2ccfeebe5ce8eb3cd0c60c3c5b35",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "ros_distro": os.environ.get("ROS_DISTRO"),
        "dependencies": {name: version(name) for name in ("numpy", "transforms3d")},
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "poses": [],
    }
    processes = []
    logs = []
    node = None
    try:
        if data["source_sha256"] != SOURCE_PIN:
            raise ValueError("Pinned IdealAgent source changed")
        rclpy.init()
        node = Node("gp_attainability_compatibility_probe")
        clock_pub = node.create_publisher(Clock, "/clock", 10)
        poses = {}
        subscriptions = []
        pubs = []
        for robot in range(2):

            def receive(message, robot=robot):
                poses[robot] = message

            subscriptions.append(
                node.create_subscription(PoseStamped, f"/agent{robot}/pose", receive, 10)
            )
            pubs.append(node.create_publisher(Twist, f"/agent{robot}/cmd_vel", 10))
            log = (OUT / f"agent{robot}.log").open("w")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    [
                        "ros2",
                        "run",
                        "robot_model",
                        "ideal_agent",
                        "--ros-args",
                        "-r",
                        f"__ns:=/agent{robot}",
                        "-p",
                        f"init_position:=[0.0,{float(robot)}]",
                        "-p",
                        "use_sim_time:=true",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        spin_until(
            node,
            lambda: (
                all(pub.get_subscription_count() >= 1 for pub in pubs)
                and clock_pub.get_subscription_count() >= 2
                and all(node.count_publishers(f"/agent{robot}/pose") >= 1 for robot in range(2))
            ),
            30.0,
            processes,
        )
        clock_pub.publish(Clock())
        for _ in range(3):
            for pub in pubs:
                command = Twist()
                command.linear.x = 0.26
                pub.publish(command)
            rclpy.spin_once(node, timeout_sec=0.1)
        for tick in range(1, 21):
            nanos = tick * 100_000_000
            clock = Clock()
            clock.clock.sec = nanos // 1_000_000_000
            clock.clock.nanosec = nanos % 1_000_000_000
            clock_pub.publish(clock)

            def reached(expected_ns=nanos):
                return len(poses) == 2 and all(
                    m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec == expected_ns
                    for m in poses.values()
                )

            spin_until(node, reached, processes=processes)
            for robot, message in sorted(poses.items()):
                xy = (float(message.pose.position.x), float(message.pose.position.y))
                assert math.isclose(xy[0], tick * 0.026, abs_tol=1e-12)
                assert math.isclose(xy[1], robot, abs_tol=1e-12)
                assert message.header.frame_id == "world"
                data["poses"].append(
                    {
                        "robot": robot,
                        "acquired_s": nanos / 1e9,
                        "xy": xy,
                        "frame": message.header.frame_id,
                    }
                )
        ledger = SampleLedger(robots=2, sensing_period_s=2.0, deadline_s=2.0)
        data["measurements"] = []
        for row in data["poses"][-2:]:
            receipt = PoseReceipt(
                row["robot"], row["acquired_s"], 2.0, tuple(row["xy"]), row["frame"]
            )
            measurement = ledger.receive(receipt, value=1.25)
            data["measurements"].append(vars(measurement))
        data["passed"] = True
    except Exception:
        data["failure"] = traceback.format_exc()
        raise
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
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
        output.write_text(json.dumps(data, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": data["passed"],
                "pose_messages": len(data["poses"]),
                "scope": "real ROS topic compatibility only",
            }
        )
    )


if __name__ == "__main__":
    main()
