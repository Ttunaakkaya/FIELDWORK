"""Shared analytic sensor field for declared native simulation and ROS profiles.

This is a project-defined synthetic environment, not the benchmark's coverage
importance field. Only sensor acquisition and offline map-error scoring call it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from attain_sampling.gp.protocol import FloatArray


def benchmark_field(points: FloatArray, specification: Mapping[str, Any]) -> FloatArray:
    """Evaluate a finite sum of spatial sine components in world coordinates.

    Each component is [amplitude, x_frequency, y_frequency, phase]. Frequencies
    have units radians/metre; offset is a two-dimensional world-frame origin.
    """
    xy = np.asarray(points, dtype=float)
    offset = np.asarray(specification["offset"], dtype=float)
    components = np.asarray(specification["components"], dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or offset.shape != (2,)
        or components.ndim != 2
        or components.shape[1] != 4
        or not len(components)
        or not all(np.all(np.isfinite(a)) for a in (xy, offset, components))
    ):
        raise ValueError("Invalid finite native field specification or points")
    return np.asarray(
        np.sin((xy - offset) @ components[:, 1:3].T + components[:, 3]) @ components[:, 0],
        dtype=float,
    )
