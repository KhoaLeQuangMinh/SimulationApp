"""The diaphragm (not segmented): a dome-shaped sheet whose height at every (x, y) is just below the lowest lung or
heart voxel there. The diaphragm is the 3-6 mm muscle between the lung bases and the liver, stomach and spleen. The
openings (oesophagus, aorta, IVC) inside the dome are filled, then the sheet is smoothed. Voxel indices."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata

BELOW_LUNG_MM = 3.0        # half the diaphragm's thickness: the sheet's centre line


def diaphragm_height(thorax: np.ndarray, cavity: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """(X, Y) sheet height in voxels; NaN where there is no diaphragm."""
    any_thorax = thorax.any(axis=2)
    lowest = np.where(any_thorax, np.argmax(thorax, axis=2), -1).astype(float)   # first thorax voxel from below
    dz = lowest - BELOW_LUNG_MM / spacing[2]
    dz[~any_thorax] = np.nan
    # Only where it closes the abdomen: there must be cavity just below (not lung against the chest wall)
    xs, ys = np.nonzero(any_thorax)
    zb = np.clip(dz[xs, ys].astype(int) - 2, 0, cavity.shape[2] - 1)
    keep = cavity[xs, ys, zb]
    dz[xs[~keep], ys[~keep]] = np.nan
    known = ~np.isnan(dz)
    if known.sum() < 3:
        return dz
    outline = ndi.binary_fill_holes(ndi.binary_closing(known, iterations=6))
    pts = np.argwhere(known)
    holes = np.argwhere(outline & ~known)
    if len(holes):
        dz[holes[:, 0], holes[:, 1]] = griddata(pts, dz[known], holes, method="linear")
    known = ~np.isnan(dz)
    weight = np.maximum(ndi.gaussian_filter(known.astype(float), 2.0), 1e-6)
    sm = ndi.gaussian_filter(np.where(known, dz, 0), 2.0) / weight
    return np.where(known, sm, np.nan)


def extrapolate(dz: np.ndarray) -> np.ndarray:
    """Height everywhere (nearest known value outside the dome), for splitting the thorax from the abdomen."""
    known = ~np.isnan(dz)
    if not known.any():
        return np.full(dz.shape, np.inf)
    idx = ndi.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return dz[idx[0], idx[1]]


def abdomen_below(cavity: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """The part of the cavity below the diaphragm."""
    zz = np.arange(cavity.shape[2])[None, None, :]
    return cavity & (zz < extrapolate(dz)[:, :, None])


def diaphragm_voxels(dz: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    ij = np.argwhere(~np.isnan(dz))
    k = np.clip(np.round(dz[ij[:, 0], ij[:, 1]]).astype(int), 0, shape[2] - 1)
    m[ij[:, 0], ij[:, 1], k] = True
    return m


def diaphragm_sheet(dz: np.ndarray, to_world: Callable[[np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Triangulated sheet from the height field: (vertices in world mm, triangles)."""
    known = ~np.isnan(dz)
    vid = -np.ones(dz.shape, int)
    ij = np.argwhere(known)
    vid[ij[:, 0], ij[:, 1]] = np.arange(len(ij))
    verts = to_world(np.c_[ij, dz[ij[:, 0], ij[:, 1]]])
    a, b, c, d = vid[:-1, :-1], vid[1:, :-1], vid[1:, 1:], vid[:-1, 1:]
    faces = []
    for t in ((a, b, c), (a, c, d)):
        ok = (t[0] >= 0) & (t[1] >= 0) & (t[2] >= 0)
        faces.append(np.stack([t[0][ok], t[1][ok], t[2][ok]], 1))
    return verts, np.concatenate(faces) if faces else np.zeros((0, 3), int)
