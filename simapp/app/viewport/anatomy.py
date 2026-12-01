"""Static actors: the anatomy meshes of a case and the bed. Created once per case; never changed afterwards except
for visibility, the patient-to-room matrix and the cut-away clipping."""
from __future__ import annotations

import numpy as np
import pyvista as pv

from simapp.app.viewport.layers import BED_COLOUR, BED_LENGTH, BED_THICKNESS, BED_WIDTH
from simapp.domain.types import Mesh, PreparedCase


def polydata(mesh: Mesh) -> pv.PolyData:
    """A display mesh with its own copy of the points: VTK would otherwise share the case's array, and moving the
    liver on screen would overwrite the case's CT shape."""
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    faces = np.hstack([np.full((len(tri), 1), 3, dtype=np.int64), tri]).ravel()
    return pv.PolyData(np.array(mesh.vertices, dtype=float, copy=True), faces)


def bed_box(case: PreparedCase) -> pv.PolyData:
    """The bed in the patient frame: its top touches the back-most point of the body, centred under the body."""
    b = case.landmarks.get("bed")
    if b is None:                                      # no body outline: put it under the lowest anatomy point
        lowest = min((m.vertices[:, 1].min() for m in case.anatomy.values()), default=-0.15)
        b = np.array([0.0, lowest, 0.0])
    return pv.Box(bounds=(b[0] - BED_WIDTH / 2, b[0] + BED_WIDTH / 2, b[1] - BED_THICKNESS, b[1],
                          b[2] - BED_LENGTH / 2, b[2] + BED_LENGTH / 2))


def add_anatomy(plotter, case: PreparedCase) -> dict[str, object]:
    """Add every anatomy mesh and the bed; returns name -> actor."""
    actors = {}
    for name, mesh in case.anatomy.items():
        opacity = case.opacities.get(name, 1.0)
        actors[name] = plotter.add_mesh(polydata(mesh), color=case.colours.get(name, "#cccccc"), opacity=opacity,
                                        smooth_shading=True, name=f"anatomy:{name}", pickable=False,
                                        specular=0.2 if opacity == 1.0 else 0.0)
    actors["bed"] = plotter.add_mesh(bed_box(case), color=BED_COLOUR, name="bed", pickable=False)
    return actors
