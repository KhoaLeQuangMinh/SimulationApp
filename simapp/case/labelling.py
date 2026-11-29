"""What each liver surface point touches on the CT: the nearest neighbour within reach (priority order)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from simapp.case.anatomy_names import CONTACTS
from simapp.case.loader import CaseVolume

MARGIN_VOX = 12


def classify_surface(vol: CaseVolume, vertices_mm: np.ndarray) -> np.ndarray:
    """Class index per vertex into CONTACT_NAMES (the last index is the free surface).
    Needs the derived masks "@diaphragm" and "@wall" registered on the volume."""
    ijk = vol.to_voxel(vertices_mm)
    lo = np.maximum(ijk.min(0) - MARGIN_VOX, 0)
    hi = np.minimum(ijk.max(0) + MARGIN_VOX + 1, vol.shape)
    crop = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    local = ijk - lo
    free = len(CONTACTS)
    cls = np.full(len(vertices_mm), free)
    for c, (_, names, reach) in enumerate(CONTACTS):
        m = vol.union(names)[crop]
        if not m.any():
            continue
        d = ndi.distance_transform_edt(~m, sampling=vol.spacing)[local[:, 0], local[:, 1], local[:, 2]]
        cls[(d <= reach) & (cls == free)] = c
    return cls
