"""Gravity in the patient frame (x patient's right, y front, z head) from the table angles."""
from __future__ import annotations

import numpy as np

G = 9.81


def gravity_direction(head_up_deg: float, left_down_deg: float) -> np.ndarray:
    """Unit gravity vector. Supine: straight to the back (0, -1, 0). Head-up (reverse Trendelenburg) tips it toward
    the feet; left-side-down tilt toward the patient's left."""
    t, f = np.radians(head_up_deg), np.radians(left_down_deg)
    return np.array([-np.cos(t) * np.sin(f), -np.cos(t) * np.cos(f), -np.sin(t)])


def ramp(time: float, ramp_time: float) -> float:
    """Load factor 0..1: loads are applied gradually over ramp_time to avoid a sudden jolt."""
    return 1.0 if ramp_time <= 0 else min(1.0, time / ramp_time)
