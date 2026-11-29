"""The body outline from the CT itself."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

BODY_HU = -500          # air vs. tissue


def body_mask(ct: np.ndarray, threshold: float = BODY_HU) -> np.ndarray:
    """Everything denser than air, minus the scanner table: the largest connected blob, holes filled per slice."""
    b = ndi.binary_opening(ct > threshold, iterations=2)
    lab, n = ndi.label(b)
    if n == 0:
        return b
    b = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    for z in range(b.shape[2]):
        b[:, :, z] = ndi.binary_fill_holes(b[:, :, z])
    return b
