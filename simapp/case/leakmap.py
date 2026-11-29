"""Distance outside the space the liver may occupy (0 inside), cropped around the liver, for the leak measure."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from simapp.case.loader import CaseVolume


def leak_map(vol: CaseVolume, allowed: np.ndarray, centre_mm: np.ndarray,
             margin_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """(distance in metres on a crop of the CT grid, 4x4 transform from liver-centred metres to crop voxel indices)."""
    idx = np.argwhere(vol.mask("liver"))
    marg = int(margin_mm / vol.spacing.min())
    lo, hi = np.maximum(idx.min(0) - marg, 0), np.minimum(idx.max(0) + marg + 1, vol.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    dist = (ndi.distance_transform_edt(~allowed[sl], sampling=vol.spacing) / 1000.0).astype(np.float32)
    # x_m -> world mm: 1000 x + centre; world mm -> voxel: A^-1 (mm - t); voxel -> crop: - lo
    to_mm = np.eye(4)
    to_mm[:3, :3] *= 1000.0
    to_mm[:3, 3] = centre_mm
    to_crop = np.eye(4)
    to_crop[:3, 3] = -lo
    return dist, to_crop @ np.linalg.inv(vol.affine) @ to_mm
