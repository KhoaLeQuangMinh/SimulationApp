"""The laparoscope (domain/camera.py): its pose from the front, the pinhole maths, what it sees, and the abdominal
wall that keeps it inside the body. Checked on spheres, where the answers are known exactly."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from simapp.domain import camera as cam
from simapp.domain.geometry import face_area_normals

R = 0.08


def sphere(n=8000, r=R, centre=(0.0, 0.0, 0.0)):
    """An outward-wound triangulated sphere (a convex hull of evenly spread points)."""
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    v = r * np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    t = ConvexHull(v).simplices
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    inward = (np.cross(b - a, c - a) * (a + b + c)).sum(1) < 0
    t[inward] = t[inward][:, ::-1]
    return v + np.asarray(centre), t


def test_straight_from_the_front_with_the_head_up_in_the_image():
    v, t = sphere()
    c = cam.laparoscope(v, t, {"camera.from_right": 0.0, "camera.from_feet": 0.0, "camera.distance": 0.1})
    assert np.allclose(c.target, [0, R, 0], atol=2e-3)                 # the first surface point in front
    assert np.allclose(c.position, c.target + [0, 0.1, 0], atol=1e-9) and c.distance == pytest.approx(0.1)
    right, down, forward = c.axes
    assert np.allclose(forward, [0, -1, 0]) and np.allclose(down, [0, 0, -1]) and np.allclose(right, [-1, 0, 0])
    assert np.allclose(c.axes @ c.axes.T, np.eye(3)) and np.linalg.det(c.axes) == pytest.approx(1.0)


def test_angles_place_the_camera_toward_the_right_and_the_feet_and_back():
    v, t = sphere()
    values = {"camera.from_right": 30.0, "camera.from_feet": 50.0, "camera.distance": 0.12}
    c = cam.laparoscope(v, t, values)
    d = (c.position - c.target) / c.distance
    assert d[0] > 0 and d[2] < 0 and d[1] > 0                         # right, feet, still in front
    assert cam.angles_toward(c.position, v, values) == pytest.approx((30.0, 50.0), abs=1e-6)


def test_roll_turns_the_image_about_the_viewing_direction():
    v, t = sphere()
    a = cam.laparoscope(v, t, {"camera.from_feet": 0.0})
    b = cam.laparoscope(v, t, {"camera.from_feet": 0.0, "camera.roll": 90.0})
    assert np.allclose(a.axes[2], b.axes[2]) and abs(a.axes[1] @ b.axes[1]) < 1e-9


def test_pinhole_projection():
    v, t = sphere()
    c = cam.laparoscope(v, t, {"camera.fov": 70.0, "camera.image": "4:3"})
    assert (c.width, c.height) == (960, 720)
    assert c.intrinsics[0, 0] == pytest.approx(480 / np.tan(np.radians(35)))
    uv, z = c.project(c.position + 0.07 * c.axes[2])
    assert np.allclose(uv, [[480, 360]]) and z[0] == pytest.approx(0.07)
    uv, _ = c.project(c.frustum(0.05))
    assert np.allclose(uv, [[0, 0], [960, 0], [960, 720], [0, 720]])
    m = c.world_to_camera
    assert np.allclose(m[:3, :3] @ c.position + m[:3, 3], 0)


@pytest.mark.parametrize("distance, fov", [(0.10, 90.0), (0.30, 60.0)])
def test_sees_the_near_cap_of_a_sphere_like_a_ray_to_every_vertex(distance, fov):
    v, t = sphere()
    c = cam.laparoscope(v, t, {"camera.from_feet": 0.0, "camera.distance": distance, "camera.fov": fov})
    seen = cam.seen_vertices(c, v, t)
    exact = ((c.position - v) * v).sum(1) > 0               # in front of the horizon: what a ray to it reaches
    assert np.mean(seen != exact) < 0.002
    area = np.linalg.norm(face_area_normals(v, t), axis=1)
    share = area[cam.seen_triangles(c, v, t)].sum() / area.sum()
    cap = (1 - R / np.linalg.norm(c.position)) / 2                       # the smooth sphere's visible cap
    assert cap - 0.02 < share <= cap


def test_a_nearer_sphere_hides_part_of_a_farther_one():
    near_v, near_t = sphere(3000, 0.03, (0.0, 0.12, 0.0))
    far_v, far_t = sphere(6000)
    v, t = np.concatenate([near_v, far_v]), np.concatenate([near_t, far_t + len(near_v)])
    c = cam.laparoscope(far_v, far_t, {"camera.from_feet": 0.0, "camera.distance": 0.2, "camera.fov": 80.0})
    seen = cam.seen_vertices(c, v, t)[len(near_v):]
    d = far_v - c.position                                      # does the ray to each vertex pass the near sphere?
    along = ((np.array([0.0, 0.12, 0.0]) - c.position) * d).sum(1) / (d * d).sum(1)
    closest = c.position + along[:, None] * d - np.array([0.0, 0.12, 0.0])
    hidden = (np.linalg.norm(closest, axis=1) < 0.03) & (along > 0) & (along < 1)
    front = ((c.position - far_v) * far_v).sum(1) > 0
    assert hidden[front].sum() > 100                                   # the test means something
    assert np.mean(seen[front] != ~hidden[front]) < 0.01


def test_only_whats_inside_the_image():
    v, t = sphere()
    narrow = cam.laparoscope(v, t, {"camera.from_feet": 0.0, "camera.distance": 0.1, "camera.fov": 30.0})
    wide = cam.laparoscope(v, t, {"camera.from_feet": 0.0, "camera.distance": 0.1, "camera.fov": 100.0})
    assert 0 < cam.seen_vertices(narrow, v, t).sum() < cam.seen_vertices(wide, v, t).sum()
    uv, _ = narrow.project(v[cam.seen_vertices(narrow, v, t)])
    assert (uv >= 0).all() and (uv[:, 0] < 960).all() and (uv[:, 1] < 540).all()


def flat_skin(height=0.1):
    x, z = np.meshgrid(np.arange(-0.3, 0.3, 0.004), np.arange(-0.4, 0.4, 0.004))
    return np.c_[x.ravel(), np.full(x.size, height), z.ravel()]


def test_the_abdominal_wall_keeps_the_lens_inside():
    v, t = sphere()
    skin = cam.FrontSkin.of(flat_skin(0.1))
    assert skin.depth(np.array([0.0, 0.05, 0.0])) == pytest.approx(0.05)
    assert skin.depth(np.array([5.0, 0.0, 0.0])) is None                  # beyond the body's side
    values = {"camera.from_feet": 0.0, "camera.distance": 0.2, "camera.wall_lift": 0.03}
    c = cam.laparoscope(v, t, values, skin)
    assert c.limited and c.position[1] <= 0.1 + 0.03 - cam.WALL + 1e-9       # the lifted skin minus the wall
    assert c.distance == pytest.approx(0.1 + 0.03 - cam.WALL - R, abs=0.0025)
    free = cam.laparoscope(v, t, {**values, "camera.distance": 0.02}, skin)
    assert not free.limited and free.distance == pytest.approx(0.02)


def test_random_views_stay_in_their_ranges():
    rng = np.random.default_rng(1)
    for _ in range(20):
        view = cam.random_view(rng)
        for key, (lo, hi) in cam.RANDOM_RANGES.items():
            assert lo <= view[key] <= hi
        assert view["camera.image"] in cam.IMAGES and view["camera.fov"] == 70.0
