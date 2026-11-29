"""Landmarks: the umbilicus (where the first port and the CO2 go in) and the bed under the patient's back."""
from __future__ import annotations

import numpy as np

from simapp.case.loader import CaseVolume


def umbilicus(vol: CaseVolume, body: np.ndarray) -> np.ndarray | None:
    """Front midline skin point at the level of the L3/L4 disc (world mm), or None without those vertebrae."""
    if not (vol.mask("vertebrae_L3").any() and vol.mask("vertebrae_L4").any()):
        return None
    l3 = vol.to_world(np.argwhere(vol.mask("vertebrae_L3")))
    l4 = vol.to_world(np.argwhere(vol.mask("vertebrae_L4")))
    point = np.array([l3[:, 0].mean(), 0.0, (l3[:, 2].mean() + l4[:, 2].mean()) / 2])
    i, _, k = vol.to_voxel(point[None])[0]
    column = np.argwhere(body[i, :, k])[:, 0]
    if not len(column):
        return None
    ends = vol.to_world(np.array([[i, column.min(), k], [i, column.max(), k]]))
    return ends[np.argmax(ends[:, 1])]                     # the anterior skin (largest y = front)


def bed_point(vol: CaseVolume, body: np.ndarray) -> np.ndarray:
    """A point on the bed: the body's centre (x, z) at the level of its back-most point (smallest world y), world mm.

    Measured in world coordinates, not voxel rows: CT grids can be slightly rotated (s0050's is 2.8 degrees), so the
    lowest voxel row is not the lowest point."""
    world = vol.to_world(np.argwhere(body))
    centre = world.mean(0)
    return np.array([centre[0], world[:, 1].min(), centre[2]])
