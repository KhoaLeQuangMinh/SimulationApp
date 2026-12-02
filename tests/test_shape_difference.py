"""Point-to-surface distance and the shape difference between two liver surfaces (pure maths)."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.domain.metrics import closest_points_on_triangles, shape_difference, surface_distance

A, B, C = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])


@pytest.mark.parametrize("p, expected", [
    ((0.2, 0.2, 0.5), (0.2, 0.2, 0.0)),        # above the face
    ((-1.0, -1.0, 0.0), (0.0, 0.0, 0.0)),      # beyond vertex a
    ((2.0, -0.5, 0.0), (1.0, 0.0, 0.0)),       # beyond vertex b
    ((0.5, -1.0, 0.3), (0.5, 0.0, 0.0)),       # beyond edge ab
    ((-1.0, 0.5, 0.0), (0.0, 0.5, 0.0)),       # beyond edge ac
    ((1.0, 1.0, 0.0), (0.5, 0.5, 0.0)),        # beyond edge bc
    ((0.0, 3.0, 0.0), (0.0, 1.0, 0.0)),        # beyond vertex c
])
def test_closest_point_on_a_triangle(p, expected):
    q = closest_points_on_triangles(np.array([p]), A[None], B[None], C[None])
    assert np.allclose(q[0], expected)


def sphere(n_theta=24, n_phi=48, r=1.0):
    import pyvista as pv
    s = pv.Sphere(radius=r, theta_resolution=n_phi, phi_resolution=n_theta).triangulate()
    return np.asarray(s.points), s.faces.reshape(-1, 4)[:, 1:]


def test_distance_to_a_surface_matches_brute_force():
    v, t = sphere()
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(300, 3)) * 0.8
    brute = np.array([np.linalg.norm(p - closest_points_on_triangles(np.repeat(p[None], len(t), 0), v[t[:, 0]],
                                                                       v[t[:, 1]], v[t[:, 2]]), axis=1).min()
                      for p in pts])
    assert np.allclose(surface_distance(pts, v, t), brute)


def test_a_bigger_sphere_is_its_radius_difference_away():
    v, t = sphere()
    d = surface_distance(v * 1.01, v, t)
    assert np.allclose(d, 0.01, atol=1e-3)


def test_shape_difference_point_to_point_and_across_meshes():
    v, t = sphere()
    moved = v + [0.002, 0.0, 0.0]
    same = shape_difference(moved, v, t, same_mesh=True)
    assert same.point_to_point and np.isclose(same.mean, 0.002) and np.allclose(same.shift, [0.002, 0, 0])
    fine_v, fine_t = sphere(48, 96)
    other = shape_difference(fine_v, v, t, same_mesh=False)       # same sphere, different mesh
    # only the coarse sphere's faceting remains: its flat triangles sit up to r(1 - cos 3.75 deg) ~ 2-4 mm inside
    assert not other.point_to_point and other.shift is None and other.max < 0.005
