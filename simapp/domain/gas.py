"""Where the CO2 sits: the gas collects at the top (against gravity) and displaces the mobile abdominal contents."""
from __future__ import annotations

import numpy as np


def gas_level(points: np.ndarray, point_volume: float, up: np.ndarray, gas_volume: float) -> float:
    """Height (along `up`) of the gas / contents interface: `gas_volume` of the mobile contents lies above it.
    points: (p, 3) mobile-contents sample points, each standing for `point_volume` (same units as gas_volume)."""
    h = np.sort(points @ up)[::-1]
    k = int(round(gas_volume / point_volume))
    return float(h[min(max(k, 0), len(h) - 1)])
