"""Measurements of a simulated liver shape (pure numpy)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simapp.domain.types import LeakMap

LEAK_THRESHOLD = 0.003      # m: more than 3 mm inside a neighbour counts as leaking (the CT shape itself scores 0 %)


@dataclass(frozen=True)
class DisplacementStats:
    max: float      # m
    mean: float
    p95: float


def displacement(positions: np.ndarray, reference: np.ndarray) -> DisplacementStats:
    d = np.linalg.norm(positions - reference, axis=1)
    return DisplacementStats(float(d.max()), float(d.mean()), float(np.percentile(d, 95)))


def mean_shift(positions: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(3,) average movement vector, m (patient frame: +x right, +y front, +z head)."""
    return (positions - reference).mean(0)


def describe_shift(v: np.ndarray, min_mm: float = 0.5) -> str:
    """'4.4 mm back, 3.6 mm feet' (patient frame)."""
    words = (("right", "left"), ("front", "back"), ("head", "feet"))
    parts = [f"{abs(c) * 1000:.1f} mm {words[i][0] if c > 0 else words[i][1]}" for i, c in enumerate(v)
             if abs(c) * 1000 >= min_mm]
    return ", ".join(parts) or f"< {min_mm} mm"


def distance_outside(points: np.ndarray, leak_map: LeakMap) -> np.ndarray:
    """(n,) distance (m) of each point outside the space the liver may occupy (0 inside)."""
    v = np.c_[points, np.ones(len(points))] @ leak_map.world_to_voxel.T
    ijk = np.clip(np.round(v[:, :3]).astype(int), 0, np.array(leak_map.distance.shape) - 1)
    return leak_map.distance[tuple(ijk.T)]


def leak_fraction(points: np.ndarray, leak_map: LeakMap, exclude: np.ndarray | None = None,
                  threshold: float = LEAK_THRESHOLD) -> float:
    """Share of surface points more than `threshold` inside a neighbour; `exclude` masks points that are allowed to
    press in (soft contacts)."""
    out = distance_outside(points, leak_map) > threshold
    if exclude is not None:
        out &= ~exclude
    return float(out.mean())


def region_means(displacements: np.ndarray, classes: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    return {n: float(displacements[classes == k].mean()) for k, n in enumerate(names) if (classes == k).any()}


def closest_points_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The point of each triangle (a, b, c) closest to each point p; all (n, 3). Region tests from Ericson,
    Real-Time Collision Detection, section 5.1.5, vectorised: the first region that applies wins."""
    def dot(u, v):
        return (u * v).sum(-1)
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp, cp = p - b, p - c
    d3, d4 = dot(ab, bp), dot(ac, bp)
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    out = np.empty_like(p)
    todo = np.ones(len(p), bool)

    def take(mask, value):
        m = todo & mask
        out[m] = value[m]
        todo[m] = False
    with np.errstate(divide="ignore", invalid="ignore"):
        take((d1 <= 0) & (d2 <= 0), a)                                                     # vertex a
        take((d3 >= 0) & (d4 <= d3), b)                                                    # vertex b
        take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3))[:, None] * ab)        # edge ab
        take((d6 >= 0) & (d5 <= d6), c)                                                    # vertex c
        take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6))[:, None] * ac)        # edge ac
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        take((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + w[:, None] * (c - b))        # edge bc
        s = 1.0 / (va + vb + vc)
        take(np.ones(len(p), bool), a + (vb * s)[:, None] * ab + (vc * s)[:, None] * ac)  # inside the face
    return out


def surface_distance(points: np.ndarray, vertices: np.ndarray, triangles: np.ndarray, k: int = 8) -> np.ndarray:
    """(n,) distance from each point to a triangle surface: exact point-to-triangle distances over the triangles
    around each point's k nearest vertices (on a reasonably even mesh the closest triangle is always among them)."""
    return closest_triangles(points, vertices, triangles, k)[0]


def closest_triangles(points: np.ndarray, vertices: np.ndarray, triangles: np.ndarray, k: int = 8
                      ) -> tuple[np.ndarray, np.ndarray]:
    """(n,) distance from each point to a triangle surface, and (n,) the index of the nearest triangle (see
    surface_distance)."""
    from scipy.spatial import cKDTree
    triangles = np.asarray(triangles)
    k = min(k, len(vertices))
    corners = triangles.ravel()
    order = np.argsort(corners, kind="stable")
    degree = np.bincount(corners, minlength=len(vertices))
    start = np.r_[0, np.cumsum(degree)[:-1]]
    around = np.full((len(vertices), max(int(degree.max()), 1)), -1)      # triangles around each vertex
    sorted_vertex = corners[order]
    around[sorted_vertex, np.arange(len(order)) - start[sorted_vertex]] = order // 3
    _, near = cKDTree(vertices).query(points, k)
    candidates = around[np.asarray(near).reshape(len(points), -1)].reshape(len(points), -1)
    rows, cols = np.nonzero(candidates >= 0)
    t = triangles[candidates[rows, cols]]
    q = closest_points_on_triangles(points[rows], vertices[t[:, 0]], vertices[t[:, 1]], vertices[t[:, 2]])
    d = np.full(candidates.shape, np.inf)
    d[rows, cols] = np.linalg.norm(points[rows] - q, axis=1)
    best = d.argmin(1)
    return d[np.arange(len(points)), best], candidates[np.arange(len(points)), best]


@dataclass(frozen=True)
class ShapeDifference:
    """How far one liver surface is from another, at each point of the first (docs/PLAN.md, section 9)."""

    per_point: np.ndarray         # (n,) m
    point_to_point: bool          # True: same mesh, each point to its own counterpart; False: to the other surface
    mean: float
    p95: float
    max: float
    shift: np.ndarray | None      # (3,) mean movement (point to point only), m


def shape_difference(a: np.ndarray, b: np.ndarray, b_triangles: np.ndarray, same_mesh: bool) -> ShapeDifference:
    """Difference of surface a from surface b. On the same mesh, point to point (it sees sliding along the surface
    too); on different meshes (e.g. Interactive against Final), each point of a to the nearest point of b's surface."""
    if same_mesh:
        d, shift = np.linalg.norm(a - b, axis=1), (a - b).mean(0)
    else:
        d, shift = surface_distance(a, b, b_triangles), None
    return ShapeDifference(d, same_mesh, float(d.mean()), float(np.percentile(d, 95)), float(d.max()), shift)
