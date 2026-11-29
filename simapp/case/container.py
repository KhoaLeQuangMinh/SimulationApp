"""The space the liver may occupy and its boundary (the collision surface).

Allowed space = liver + gallbladder + (abdominal cavity minus every other organ and the wall), restricted to the part
connected to the liver within a margin around it. The boundary is placed half a voxel outside the allowed space
(level 0.3 instead of 0.5), so the liver starts just inside it rather than overlapping. Each boundary triangle is
tagged with the soft neighbour it belongs to, if any, so soft-contact regions can remove it.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from simapp.case.anatomy_names import OBSTACLES, SOFT_NEIGHBOURS
from simapp.case.loader import CaseVolume
from simapp.case.meshing.surface import mask_to_surface


def allowed_space(vol: CaseVolume, abdomen: np.ndarray, wall: np.ndarray) -> np.ndarray:
    return vol.mask("liver") | vol.mask("gallbladder") | (abdomen & ~vol.union(OBSTACLES) & ~wall)


def container_surface(vol: CaseVolume, allowed: np.ndarray, margin_mm: float, level: float,
                      max_triangles: int) -> tuple[np.ndarray, np.ndarray]:
    """Boundary of the allowed space near the liver: (vertices in world mm, triangles)."""
    liver = vol.mask("liver")
    idx = np.argwhere(liver)
    marg = int(margin_mm / vol.spacing.min())
    lo, hi = np.maximum(idx.min(0) - marg, 0), np.minimum(idx.max(0) + marg + 1, vol.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    crop = np.zeros_like(allowed)
    crop[sl] = allowed[sl]
    lab, _ = ndi.label(crop)
    crop = lab == np.bincount(lab[liver]).argmax()               # the free space connected to the liver
    out = mask_to_surface(crop, vol.to_world, max_triangles, smooth=0.7, level=level)
    if out is None:
        raise ValueError("empty allowed space around the liver")
    return out


def soft_owner(vol: CaseVolume, vertices_mm: np.ndarray, triangles: np.ndarray,
               within_mm: float) -> tuple[np.ndarray, tuple[str, ...]]:
    """Per triangle: index into the soft-neighbour names of the neighbour it lies against (within within_mm), or -1."""
    names = tuple(SOFT_NEIGHBOURS)
    centroids = vertices_mm[triangles].mean(1)
    ijk = vol.to_voxel(centroids)
    owner = np.full(len(triangles), -1)
    for k, name in enumerate(names):
        m = vol.union(SOFT_NEIGHBOURS[name])
        if not m.any():
            continue
        lo = np.maximum(ijk.min(0) - 4, 0)
        hi = np.minimum(ijk.max(0) + 5, vol.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        d = ndi.distance_transform_edt(~m[sl], sampling=vol.spacing)
        loc = ijk - lo
        near = d[loc[:, 0], loc[:, 1], loc[:, 2]] < within_mm
        owner[near & (owner < 0)] = k
    return owner, names
