"""Small transport-independent contracts for the pinned lab benchmark.

This module is integration preparation, not a ROS runtime or a safety filter.
The benchmark's coverage importance must never be supplied as a GP observation.
"""

from dataclasses import dataclass
from math import isclose, isfinite


@dataclass(frozen=True)
class PoseReceipt:
    robot: int
    acquired_s: float
    received_s: float
    xy: tuple[float, float]
    frame: str = "world"


@dataclass(frozen=True)
class Measurement:
    robot: int
    epoch: int
    acquired_s: float
    received_s: float
    xy: tuple[float, float]
    value: float


class SampleLedger:
    """Admit explicitly acquired measurements on the frozen sensing clock.

    A stale pose is never relabelled as a newly acquired sample. The acquisition
    provider must deliver a pose stamped at the prescribed sensing epoch; missing
    epochs stay missing. Receipt may be late, but never later than the mission
    deadline. The caller updates its GP once for each returned measurement.
    """

    def __init__(self, robots: int, sensing_period_s: float, deadline_s: float) -> None:
        if robots < 1 or not isfinite(sensing_period_s) or sensing_period_s <= 0:
            raise ValueError("Positive robot count and sensing period required")
        if not isfinite(deadline_s) or deadline_s < 0:
            raise ValueError("Nonnegative finite mission deadline required")
        self.robots = robots
        self.sensing_period_s = sensing_period_s
        self.deadline_s = deadline_s
        self._seen: set[tuple[int, int]] = set()

    def receive(self, pose: PoseReceipt, value: float) -> Measurement:
        if pose.robot not in range(self.robots) or pose.frame != "world":
            raise ValueError("Unknown robot or coordinate frame")
        scalars = (pose.acquired_s, pose.received_s, *pose.xy, value)
        if len(pose.xy) != 2 or not all(isfinite(item) for item in scalars):
            raise ValueError("Finite two-dimensional acquisition required")
        if not 0 <= pose.acquired_s <= pose.received_s <= self.deadline_s:
            raise ValueError("Receipt must follow acquisition within the original deadline")
        epoch = round(pose.acquired_s / self.sensing_period_s)
        if not isclose(pose.acquired_s, epoch * self.sensing_period_s, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Pose stamp is not a prescribed sensing epoch")
        key = (pose.robot, epoch)
        if key in self._seen:
            raise ValueError("Duplicate acquisition")
        self._seen.add(key)
        return Measurement(
            pose.robot, epoch, pose.acquired_s, pose.received_s, pose.xy, float(value)
        )


def target_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    bounds: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Validate coordinates for the upstream two-pose target_line interface.

    The upstream LOS divides by segment length; a zero-length 'hold' segment is
    invalid. This guard checks payload shape/domain, not inter-robot safety or
    vehicle reachability. The selected controller must establish those separately.
    """
    if len(start) != 2 or len(end) != 2 or len(bounds) != 2:
        raise ValueError("Two-dimensional segment and bounds required")
    if not all(len(axis) == 2 and axis[0] < axis[1] for axis in bounds):
        raise ValueError("Increasing coordinate bounds required")
    if not all(isfinite(item) for point in (start, end, *bounds) for item in point):
        raise ValueError("Finite coordinates required")
    if start == end:
        raise ValueError("Upstream LOS cannot consume a zero-length segment")
    if not all(
        bounds[axis][0] <= point[axis] <= bounds[axis][1]
        for point in (start, end)
        for axis in range(2)
    ):
        raise ValueError("Segment endpoint outside the declared mission region")
    return start, end
