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
