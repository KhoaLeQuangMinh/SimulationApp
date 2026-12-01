"""Patient frame -> room frame, and the camera views (docs/PLAN.md, section 10: the patient lies on a bed).

Patient frame (all data and physics): x toward the patient's right, y toward the front, z toward the head.
Room frame (display only): x across the bed (the patient's left), y along the bed toward the head, z up; gravity
points down the screen (-z).

Pure numpy, no Qt or VTK, so the conventions are tested without a display.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The patient lies on their back: front faces up (room z), head along room y. A proper rotation then needs the
# patient's right on room -x.
FLAT = np.array([[-1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0]])


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def patient_to_room(head_up_deg: float = 0.0, left_down_deg: float = 0.0) -> np.ndarray:
    """3x3 rotation taking patient-frame vectors to the room, with the table tilted (display mode A).

    Head-up raises the head end (rotation about the room's across-bed axis); left-down lowers the patient's left side
    (about the bed's long axis). Consistent with domain.gravity: the room's down, taken back to the patient frame, is
    gravity_direction(head_up, left_down)."""
    return _rx(np.radians(head_up_deg)) @ _ry(np.radians(left_down_deg)) @ FLAT


def homogeneous(rotation: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    return m


ROOM_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class View:
    key: str              # keyboard shortcut
    label: str
    direction: tuple      # from the focus point toward the camera, patient frame: the view follows the bed
    up: tuple             # screen up, patient frame, for views that look down at the bed
    level: bool = True    # keep the room's up as the screen's up, so a tilted table shows tilted on screen


# Defined in the patient frame, so they follow the bed when the table tilts
VIEWS: dict[str, View] = {
    "surgeon": View("1", "Surgeon's view", (1.0, 0.75, -0.35), (0.0, 1.0, 0.0)),   # patient's right side, above
    "above": View("2", "Above", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), level=False),    # head at the top, right on the left
    "right": View("3", "Right side", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "left": View("4", "Left side", (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "head": View("5", "Head end", (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "feet": View("6", "Feet end", (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
}


def camera(view: View, rotation: np.ndarray, focus_room: np.ndarray, distance: float):
    """(position, focal point, view up) in the room for a view, given the current patient-to-room rotation.

    The viewing direction follows the bed. Screen up is the room's up for the level views (gravity points down the
    screen and a tilted table looks tilted), and the view's own up for the views from above."""
    d = rotation @ np.asarray(view.direction, float)
    d /= np.linalg.norm(d)
    up = _perpendicular(ROOM_UP, d) if view.level else None
    if up is None:                                        # looking (nearly) straight down: use the view's own up
        up = _perpendicular(rotation @ np.asarray(view.up, float), d)
    return tuple(focus_room + distance * d), tuple(focus_room), tuple(up)


def _perpendicular(v: np.ndarray, d: np.ndarray) -> np.ndarray | None:
    """v made perpendicular to the unit vector d and normalised; None if v is (almost) along d."""
    p = v - d * (v @ d)
    n = np.linalg.norm(p)
    return p / n if n > 0.2 else None


def cut_plane(rotation: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Clipping plane (origin, normal) in the room that removes everything in front of patient-frame y = height.

    VTK keeps the side the normal points to, so the normal points toward the back."""
    return rotation @ np.array([0.0, height, 0.0]), rotation @ np.array([0.0, -1.0, 0.0])
