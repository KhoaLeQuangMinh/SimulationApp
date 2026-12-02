"""Carrying points through a tetrahedral deformation, and the rigid part of a deformation."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.domain.deform import axis_angle, embed, random_rigid, rigid_fit, rotation_angle
from simapp.domain.gravity import gravity_direction, table_rotation


def cube_mesh(n=4):
    """A cube split into tetrahedra (5 per cell is enough here: Kuhn's 6)."""
    g = np.linspace(0, 1, n + 1)
    nodes = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    idx = np.arange(len(nodes)).reshape(n + 1, n + 1, n + 1)
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = [idx[i + a, j + b, k + d] for a in (0, 1) for b in (0, 1) for d in (0, 1)]
                for path in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):      # Kuhn: 6 tets along 0 -> 7
                    p1, p2 = path
                    tets.append([c[0], c[p1], c[p1 | p2], c[7]])
    return nodes, np.array(tets)


def test_points_inside_follow_an_affine_deformation_exactly():
    nodes, tets = cube_mesh()
    a = np.array([[1.1, 0.2, 0.0], [0.0, 0.9, 0.1], [0.05, 0.0, 1.2]])
    moved = nodes @ a.T + [0.01, -0.02, 0.03]
    rng = np.random.default_rng(1)
    pts = rng.uniform(0.02, 0.98, size=(500, 3))
    e = embed(pts, nodes, tets)
    assert e.inside.all() and np.allclose(e.weights.sum(1), 1)
    assert np.allclose(e.apply(tets, moved), pts @ a.T + [0.01, -0.02, 0.03])


def test_points_just_outside_are_extended_linearly():
    nodes, tets = cube_mesh()
    moved = nodes * 1.5
    pts = np.array([[1.01, 0.5, 0.5], [0.5, -0.01, 0.5]])
    e = embed(pts, nodes, tets)
    assert not e.inside.any() and np.allclose(e.apply(tets, moved), pts * 1.5)


def test_rigid_fit_recovers_a_rotation_and_a_shift():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(200, 3))
    r = axis_angle([1.0, 2.0, 0.5], 25.0)
    rr, t = rigid_fit(a, a @ r.T + [0.1, 0.0, -0.2])
    assert np.allclose(rr, r) and np.allclose(t, [0.1, 0.0, -0.2]) and rotation_angle(rr) == pytest.approx(25.0)


def test_random_poses_stay_within_their_limits():
    rng = np.random.default_rng(3)
    for _ in range(50):
        r, t = random_rigid(rng, 30.0, 0.03)
        assert rotation_angle(r) <= 30.0 + 1e-9 and np.linalg.norm(t) <= 0.03 + 1e-12
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)


@pytest.mark.parametrize("head_up, left_down", [(0, 0), (20, 10), (-15, 25)])
def test_the_table_rotation_matches_the_gravity_the_physics_uses(head_up, left_down):
    r = table_rotation(head_up, left_down)
    assert np.allclose(r.T @ [0, 0, -1], gravity_direction(head_up, left_down))
