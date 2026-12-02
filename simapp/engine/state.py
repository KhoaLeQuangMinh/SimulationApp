"""SimState: an immutable copy of the simulation at one moment, published by the engine to the window."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Metric:
    value: float
    unit: str = ""
    label: str = ""


@dataclass(frozen=True)
class OverlaySpec:
    """What to draw, not how: the window's overlay layer decides the drawing.

    kind: "arrow", "plane", "points", "patch", "marker".
    data: the geometry (metres, patient frame) and style hints.
    """

    kind: str
    name: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimState:
    time: float                                   # s
    surface_positions: np.ndarray                 # (k, 3) m
    max_speed: float                              # m/s
    settled: bool
    metrics: dict[str, Metric] = field(default_factory=dict)
    overlays: tuple[OverlaySpec, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)   # per-module extras (dry mask, active nodes, ...)
    volume_positions: np.ndarray | None = None    # (n, 3) m, every node of the tetrahedral mesh (training export)
