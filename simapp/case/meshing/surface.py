"""Mask -> smoothed triangle surface (marching cubes on a gaussian-smoothed mask), in world millimetres."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from simapp.case.meshing.simplify import simplify
from simapp.domain.geometry import orient_outward

PAD = 3      # voxels around the mask's bounding box


def mask_to_surface(mask: np.ndarray, to_world: Callable[[np.ndarray], np.ndarray], max_triangles: int,
                    smooth: float = 1.0, level: float = 0.5,
                    keep_closed: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """Surface of a mask: (vertices in world mm, triangles oriented outward), or None if the mask is empty."""
    if not mask.any():
        return None
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - PAD, 0)
    hi = np.minimum(idx.max(0) + PAD + 1, mask.shape)
    sub = ndi.gaussian_filter(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32), smooth)
    sub = np.pad(sub, 1)                                   # closed surface even where the mask touches the crop
    if sub.max() <= level:
        return None
    v, f, _, _ = measure.marching_cubes(sub, level)
    v = to_world(v - 1 + lo)
    v, f = simplify(v, f, max_triangles, keep_closed=keep_closed)
    return v, orient_outward(v, f)
