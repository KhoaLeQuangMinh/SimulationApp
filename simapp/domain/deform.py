"""Carrying points through a simulated deformation, and the rigid part of a deformation (pure maths).

The simulation moves the nodes of a tetrahedral mesh. Any other point inside the liver (a full-resolution surface, a
vessel, a tumour) moves with the tetrahedron it lies in: it keeps its barycentric weights, so its new position is the
same weighted sum of the tetrahedron's moved corners. Points just outside the mesh (a finer surface sits up to ~3 mm
outside the coarse one) use the nearest tetrahedron's weights extended linearly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Embedding:
    """Where a set of points sits in a tetrahedral mesh: one tetrahedron and four weights per point."""

    tetrahedron: np.ndarray      # (n,) index into the mesh's tetrahedra
    weights: np.ndarray          # (n, 4) barycentric weights, summing to 1 (negative just outside the mesh)

    @property
    def inside(self) -> np.ndarray:
        return self.weights.min(1) >= -1e-9

    def apply(self, tetrahedra: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        """The points' positions for these (moved) node positions."""
        return np.einsum("nj,nji->ni", self.weights, nodes[tetrahedra[self.tetrahedron]])


def embed(points: np.ndarray, nodes: np.ndarray, tetrahedra: np.ndarray, k: int = 16) -> Embedding:
    """Find each point's tetrahedron among the k whose centres are nearest; a point outside the mesh gets the one it
    is least outside of."""
    from scipy.spatial import cKDTree
    k = min(k, len(tetrahedra))
    a = nodes[tetrahedra[:, 0]]
    edges = np.stack([nodes[tetrahedra[:, i]] - a for i in (1, 2, 3)], axis=2)        # (m, 3, 3)
    inverse = np.linalg.inv(edges)
    _, candidates = cKDTree(nodes[tetrahedra].mean(1)).query(points, k)
    candidates = np.asarray(candidates).reshape(len(points), -1)
    lam = np.einsum("nkij,nkj->nki", inverse[candidates], points[:, None, :] - a[candidates])
    w = np.concatenate([1.0 - lam.sum(2, keepdims=True), lam], axis=2)                 # (n, k, 4)
    best = w.min(2).argmax(1)
    rows = np.arange(len(points))
    return Embedding(candidates[rows, best], w[rows, best])


def rigid_fit(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation R and translation t that best map points a onto corresponding points b (least squares:
    b ~ R a + t; Kabsch). Whatever is left is non-rigid deformation."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cb - r @ ca


def rotation_angle(r: np.ndarray) -> float:
    """Angle of a rotation matrix, degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))


def axis_angle(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotation matrix about a unit axis (Rodrigues)."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    t = np.radians(angle_deg)
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)


def pivots_pose(rng: np.random.Generator, angle_deg: float = 20.0, shift: float = 0.005
                ) -> tuple[np.ndarray, np.ndarray]:
    """The random pose of PIVOTS's data pipeline (RigidDisplacementBlock, run_nonrigid.py: create_random_rigid_transform
    with fixed=True, 20 degrees, 5 mm): a rotation by exactly +-angle_deg about an axis drawn uniformly in a cube,
    and a translation of exactly +-shift along each axis (signs at random). Returns (rotation, translation); the
    rotation is about the liver's mean position, which the caller applies."""
    angle = float(rng.choice([-1.0, 1.0])) * angle_deg
    axis = rng.uniform(-1.0, 1.0, 3)
    axis = axis if np.linalg.norm(axis) > 0 else np.array([1.0, 0.0, 0.0])
    return axis_angle(axis, angle), rng.choice([-1.0, 1.0], 3) * shift


def random_rigid(rng: np.random.Generator, max_angle_deg: float, max_translation: float
                 ) -> tuple[np.ndarray, np.ndarray]:
    """A random pose: rotation about a random axis by an angle up to max_angle_deg, and a translation of length up to
    max_translation in a random direction (both uniform)."""
    axis = rng.normal(size=3)
    direction = rng.normal(size=3)
    rotation = axis_angle(axis, rng.uniform(0.0, max_angle_deg))
    translation = direction / np.linalg.norm(direction) * rng.uniform(0.0, max_translation)
    return rotation, translation
