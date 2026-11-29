"""Triangle-mesh geometry: areas, normals, orientation, even point sampling. numpy only."""
from __future__ import annotations

import numpy as np


def face_area_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """(m, 3) per-triangle normals scaled by the triangle's area."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return 0.5 * np.cross(b - a, c - a)


def signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Volume enclosed by a closed surface; positive when the triangles are wound with normals pointing outward."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def orient_outward(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Triangles wound so that normals point out of the enclosed volume."""
    return triangles if signed_volume(vertices, triangles) >= 0 else triangles[:, ::-1].copy()


def vertex_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """(n,) one third of the area of every triangle touching each vertex."""
    area = np.linalg.norm(face_area_normals(vertices, triangles), axis=1) / 3.0
    out = np.zeros(len(vertices))
    for i in range(3):
        np.add.at(out, triangles[:, i], area)
    return out


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """(n, 3) unit normals, area-weighted; outward if the triangles are oriented outward."""
    fn = face_area_normals(vertices, triangles)
    n = np.zeros_like(vertices, dtype=float)
    for i in range(3):
        np.add.at(n, triangles[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def boundary_edge_count(triangles: np.ndarray) -> int:
    """Edges used by exactly one triangle (0 for a closed surface)."""
    e = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def farthest_point_sample(points: np.ndarray, n: int, start: int = 0) -> np.ndarray:
    """Indices of n points spread evenly over the set (greedy farthest-point sampling)."""
    if n >= len(points):
        return np.arange(len(points))
    pick = [start]
    d = np.linalg.norm(points - points[start], axis=1)
    for _ in range(n - 1):
        i = int(d.argmax())
        pick.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return np.array(pick)
