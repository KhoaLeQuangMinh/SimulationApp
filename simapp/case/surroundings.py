"""The mobile abdominal contents around the liver (bowel, stomach, fat): their density, and the points the CO2 can
displace. Organs that stay in place are excluded (anatomy_names.FIXED_IN_PLACE)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simapp.case.anatomy_names import FIXED_IN_PLACE
from simapp.case.loader import CaseVolume

HU_CLIP = (-1000.0, 100.0)     # air .. soft tissue; contrast-enhanced values are clipped


@dataclass(frozen=True)
class Surroundings:
    density: float              # kg/m3
    mobile_ml: float
    gas_points_mm: np.ndarray   # (p, 3) world mm
    gas_point_ml: float


def density_from_hu(hu: np.ndarray) -> np.ndarray:
    """Approximate tissue density from CT number: water 1000 kg/m3, air 0, fat ~900."""
    return 1000.0 + np.clip(hu, *HU_CLIP)


def surroundings(vol: CaseVolume, abdomen: np.ndarray, point_step: int) -> Surroundings:
    mobile = abdomen & ~vol.union(FIXED_IN_PLACE)
    rho = float(density_from_hu(vol.ct[mobile]).mean()) if mobile.any() else 1000.0
    sub = np.zeros_like(mobile)
    s = point_step
    sub[::s, ::s, ::s] = mobile[::s, ::s, ::s]
    return Surroundings(rho, float(mobile.sum() * vol.voxel_ml()), vol.to_world(np.argwhere(sub)),
                        vol.voxel_ml() * s ** 3)
