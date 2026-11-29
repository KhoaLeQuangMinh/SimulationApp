"""Triangle reduction with VTK (replaces open3d's quadric decimation in the old scripts)."""
from __future__ import annotations

import numpy as np
import pyvista as pv

from simapp.domain.geometry import boundary_edge_count


def _polydata(vertices: np.ndarray, triangles: np.ndarray) -> pv.PolyData:
    faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).astype(np.int64).ravel()
    return pv.PolyData(np.asarray(vertices, float), faces)


def _arrays(mesh: pv.PolyData) -> tuple[np.ndarray, np.ndarray]:
    mesh = mesh.triangulate().clean()
    return np.asarray(mesh.points, float), mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int64)


def clean(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge duplicate points, drop degenerate triangles and unused points."""
    return _arrays(_polydata(vertices, triangles))


def simplify(vertices: np.ndarray, triangles: np.ndarray, max_triangles: int,
             keep_closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Reduce to about max_triangles. Quadric decimation (best shape); if keep_closed and it opens the surface,
    fall back to topology-preserving decimation."""
    v, f = clean(vertices, triangles)
    if len(f) <= max_triangles:
        return v, f
    reduction = 1.0 - max_triangles / len(f)
    out = _arrays(_polydata(v, f).decimate(reduction, volume_preservation=True))
    if keep_closed and (boundary_edge_count(out[1]) or not _manifold(out[1])):
        out = _arrays(_polydata(v, f).decimate_pro(reduction, preserve_topology=True))
    return out


def _manifold(triangles: np.ndarray) -> bool:
    e = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool((counts <= 2).all())


def is_closed_manifold(triangles: np.ndarray) -> bool:
    return boundary_edge_count(triangles) == 0 and _manifold(triangles)
