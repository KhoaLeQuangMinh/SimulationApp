"""Gravity in the patient frame (x patient's right, y front, z head) from the table angles."""
from __future__ import annotations

import numpy as np

G = 9.81


def gravity_direction(head_up_deg: float, left_down_deg: float) -> np.ndarray:
    """Unit gravity vector. Supine: straight to the back (0, -1, 0). Head-up (reverse Trendelenburg) tips it toward
    the feet; left-side-down tilt toward the patient's left."""
    t, f = np.radians(head_up_deg), np.radians(left_down_deg)
    return np.array([-np.cos(t) * np.sin(f), -np.cos(t) * np.cos(f), -np.sin(t)])


def table_rotation(head_up_deg: float, left_down_deg: float) -> np.ndarray:
    """3x3 rotation from the patient frame to the operating room (z up, y along the bed toward the head, x across
    it), with the table tilted. The patient lies on their back (front up, head along the bed, so their right is room
    -x); head-up raises the head end and left-down lowers the patient's left side. The room's down, taken back to the
    patient frame, is gravity_direction(head_up, left_down)."""
    t, f = np.radians(head_up_deg), np.radians(left_down_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])
    ry = np.array([[np.cos(f), 0.0, np.sin(f)], [0.0, 1.0, 0.0], [-np.sin(f), 0.0, np.cos(f)]])
    flat = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    return rx @ ry @ flat


def ramp(time: float, ramp_time: float) -> float:
    """Load factor 0..1: loads are applied gradually over ramp_time to avoid a sudden jolt."""
    return 1.0 if ramp_time <= 0 else min(1.0, time / ramp_time)
