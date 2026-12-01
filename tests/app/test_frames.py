"""Display conventions (docs/PLAN.md, section 10), checked without a display."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.app.viewport import frames
from simapp.app.viewport.layers import GROUPS, OPENED_BY_CUTAWAY, grouped, visible_by_default
from simapp.domain.gravity import gravity_direction

DOWN = np.array([0.0, 0.0, -1.0])


def test_supine_patient_lies_on_their_back():
    r = frames.patient_to_room()
    assert np.allclose(r @ [0, 1, 0], [0, 0, 1])           # front faces up
    assert np.allclose(r @ [0, 0, 1], [0, 1, 0])           # head along the bed
    assert np.isclose(np.linalg.det(r), 1.0)               # a rotation, not a mirror


@pytest.mark.parametrize("head_up, left_down", [(0, 0), (20, 10), (-15, 0), (0, -25), (30, 20)])
def test_room_down_is_the_physics_gravity(head_up, left_down):
    """Mode A: with the table tilted, the room's down taken back to the patient is the gravity the engine uses."""
    r = frames.patient_to_room(head_up, left_down)
    assert np.allclose(r.T @ DOWN, gravity_direction(head_up, left_down), atol=1e-12)


def test_head_up_raises_the_head_and_left_down_lowers_the_left():
    r = frames.patient_to_room(20, 10)
    assert (r @ [0, 0, 1])[2] > 0.3                         # head end up
    assert (r @ [-1, 0, 0])[2] < -0.15                      # patient's left down


def test_above_view_is_the_radiology_convention():
    pos, focus, up = frames.camera(frames.VIEWS["above"], frames.patient_to_room(), np.zeros(3), 1.0)
    pos, focus, up = map(np.asarray, (pos, focus, up))
    look = focus - pos
    screen_right = np.cross(look, up)
    r = frames.patient_to_room()
    assert np.allclose(look / np.linalg.norm(look), DOWN)                # looking straight down
    assert np.allclose(up, r @ [0, 0, 1])                                # head at the top of the screen
    assert np.dot(screen_right, r @ [1, 0, 0]) < -0.99                   # patient's right on the screen's left


def test_surgeon_stands_on_the_patients_right_above_the_table():
    r = frames.patient_to_room()
    pos, _, up = frames.camera(frames.VIEWS["surgeon"], r, np.zeros(3), 1.0)
    assert np.dot(pos, r @ [1, 0, 0]) > 0.5 and pos[2] > 0.3
    assert np.asarray(up)[2] > 0.5                                       # room up is screen up


def test_views_follow_the_bed():
    flat, tilted = frames.patient_to_room(), frames.patient_to_room(20, 10)
    for v in frames.VIEWS.values():
        p0 = np.asarray(frames.camera(v, flat, np.zeros(3), 1.0)[0])
        p1 = np.asarray(frames.camera(v, tilted, np.zeros(3), 1.0)[0])
        assert np.allclose(tilted @ flat.T @ p0, p1)


@pytest.mark.parametrize("name", ["surgeon", "right", "left", "head", "feet"])
def test_level_views_keep_gravity_down_the_screen(name):
    """Mode A: the screen's up is the room's up, so the tilted table shows tilted (not hidden by the camera)."""
    r = frames.patient_to_room(20, 10)
    pos, focus, up = map(np.asarray, frames.camera(frames.VIEWS[name], r, np.zeros(3), 1.0))
    d = (pos - focus) / np.linalg.norm(pos - focus)
    expected = -DOWN - d * (-DOWN @ d)
    assert np.allclose(up, expected / np.linalg.norm(expected))


def test_head_up_tilt_shows_on_screen():
    """From the patient's right with the head raised 20 degrees, the bed's long axis rises 20 degrees on screen."""
    r = frames.patient_to_room(20, 0)
    pos, focus, up = map(np.asarray, frames.camera(frames.VIEWS["right"], r, np.zeros(3), 1.0))
    right = np.cross(focus - pos, up)
    head = r @ [0, 0, 1]
    on_screen = np.array([head @ right, head @ up])
    assert np.isclose(on_screen[1] / np.linalg.norm(on_screen), np.sin(np.radians(20)))


def test_cut_plane_keeps_the_back():
    r = frames.patient_to_room(20, 10)
    origin, normal = frames.cut_plane(r, 0.02)
    back, front = r @ [0, -0.05, 0], r @ [0, 0.05, 0]
    assert np.dot(back - origin, normal) > 0 > np.dot(front - origin, normal)


def test_layers():
    names = ["liver", "bed", "skin", "small bowel", "heart", "stomach", "mystery"]
    g = grouped(names)
    assert g["Liver"] == ["liver"] and g["Other"] == ["mystery"] and "Vessels" not in g
    assert not visible_by_default("small bowel") and not visible_by_default("heart") and visible_by_default("liver")
    assert OPENED_BY_CUTAWAY <= {n for members in GROUPS.values() for n in members}
