# Live ROS integration

These files run FIELDWORK's native planners against the unmodified vehicle, pose
converter, LOS and heading controller nodes of the laboratory's
[Multi-USV Benchmark](https://github.com/htnk-lab/Multi-USV-Benchmark) in ROS 2
Humble containers.

| File | Role |
|---|---|
| `Dockerfile` | Base image: pinned `ros:humble-ros-base-jammy` digest plus the benchmark's `robot_model` package |
| `Dockerfile.control` | Adds the benchmark checkout and the control-chain check |
| `Dockerfile.recovery` | Adds the staged FIELDWORK modules and the recovery adapter |
| `ros_recovery.py` | Adapter: owns `cmd_vel`, relays poses, plans in a separate process on a wall-paced clock |
| `ros_smoke.py`, `ros_control_smoke.py`, `bridge.py` | Checks used by the two base images |
| `run_ros_recovery.ps1` | Stages the Python 3.10-compatible module subset, builds the recovery image and runs one mission |

The benchmark itself is not redistributed. Check out commit
`79e77cecf28a2ccfeebe5ce8eb3cd0c60c3c5b35` into
`ros/upstream/htnk-lab-Multi-USV-Benchmark-79e77ce` and follow
[docs/reproducing.md](../docs/reproducing.md#live-ros-integration).

The adapter holds the whole team when proposals are missing, stale or inconsistent
with the current stamped pose, and fails the run on a missed command cutoff instead
of extending the mission. `Twist` messages carry no timestamp, so freshness means a
recent receipt that matches the current pose and active line. These runs check
integration; they are not a performance comparison or a physical safety certificate.
