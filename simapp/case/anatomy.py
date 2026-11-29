"""Display meshes of everything around the liver: organs, vessels, bones, the derived wall, skin and diaphragm."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simapp.case.anatomy_names import DIAPHRAGM_COLOUR, DISPLAY_GROUPS, SKIN_COLOUR, WALL_BONES, WALL_COLOUR
from simapp.case.derived.diaphragm import diaphragm_sheet
from simapp.case.loader import CaseVolume
from simapp.case.meshing.surface import mask_to_surface


@dataclass(frozen=True)
class DisplayMesh:
    vertices_mm: np.ndarray
    triangles: np.ndarray
    colour: str
    opacity: float


def anatomy_meshes(vol: CaseVolume, body: np.ndarray, wall: np.ndarray, diaphragm_height: np.ndarray,
                   wall_triangles: int = 40000, skin_triangles: int = 30000) -> dict[str, DisplayMesh]:
    out: dict[str, DisplayMesh] = {}
    for name, (masks, colour, opacity, ntri) in DISPLAY_GROUPS.items():
        r = mask_to_surface(vol.union(masks), vol.to_world, ntri)
        if r is not None:
            out[name] = DisplayMesh(r[0], r[1], colour, opacity)
    r = mask_to_surface(wall & ~vol.union(WALL_BONES), vol.to_world, wall_triangles)
    if r is not None:
        out["body wall (muscle)"] = DisplayMesh(r[0], r[1], WALL_COLOUR, 0.55)
    r = mask_to_surface(body, vol.to_world, skin_triangles, smooth=1.5)
    if r is not None:
        out["skin"] = DisplayMesh(r[0], r[1], SKIN_COLOUR, 0.25)
    v, f = diaphragm_sheet(diaphragm_height, vol.to_world)
    if len(f):
        out["diaphragm"] = DisplayMesh(v, f, DIAPHRAGM_COLOUR, 0.6)
    return out
