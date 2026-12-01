"""Surface patches <-> mesh nodes. A support region is stored as points on the liver surface (mesh-independent) and is
mapped to the nodes of whichever mesh is simulated, so the same region fits the Interactive and the Final mesh."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from simapp.domain.support import SurfacePatch


def patch_from_vertices(vertices: np.ndarray, areas: np.ndarray, selected: np.ndarray,
                        weight: np.ndarray | None = None) -> SurfacePatch:
    """Patch made of the selected surface vertices; weights proportional to area (times an optional extra weight)."""
    w = areas[selected] * (1.0 if weight is None else weight[selected])
    total = w.sum()
    return SurfacePatch(points=vertices[selected].copy(), weights=w / total if total > 0 else w,
                        area=float(areas[selected].sum()))


def patch_to_nodes(patch: SurfacePatch, nodes: np.ndarray, candidates: np.ndarray | None = None,
                   max_distance: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """Nodes covering the patch and their weights (summing to 1).

    Each patch point goes to its nearest node among `candidates` (default: all nodes); points farther than
    `max_distance` are dropped. Several points on one node add up their weights.
    """
    cand = np.arange(len(nodes)) if candidates is None else np.asarray(candidates)
    if len(patch.points) == 0 or len(cand) == 0:
        return np.zeros(0, int), np.zeros(0)
    dist, j = cKDTree(nodes[cand]).query(patch.points)
    keep = dist <= max_distance
    idx, w = cand[j[keep]], patch.weights[keep]
    uniq, inv = np.unique(idx, return_inverse=True)
    summed = np.bincount(inv, weights=w)
    total = summed.sum()
    return uniq, (summed / total if total > 0 else summed)
