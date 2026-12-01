"""The liver actor and the CT-position wireframe.

The liver mesh is created once per case. A new state only replaces its point coordinates and colour values, so nothing
is re-created per frame (docs/PLAN.md, section 10). The lookup table changes only when the colouring option does.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from simapp.app.viewport.anatomy import polydata
from simapp.app.viewport.colormaps import Colouring
from simapp.domain.types import PreparedCase

WIREFRAME_COLOUR = "#3a3a3a"
SCALARS = "colour"


def lookup_table(c: Colouring) -> pv.LookupTable:
    if c.categories:
        rgba = [(*pv.Color(colour).int_rgb, 255) for _, colour in c.categories]
        if len(rgba) == 1:
            rgba.append(rgba[0])
        lut = pv.LookupTable()
        lut.values = np.array(rgba, dtype=np.uint8)
        lut.scalar_range = (0, len(rgba) - 1)
        return lut
    lut = pv.LookupTable(cmap=c.cmap)
    lut.scalar_range = c.clim
    return lut


class LiverView:
    def __init__(self, plotter, case: PreparedCase):
        self._plotter = plotter
        self.colour = case.colours.get("liver", "#b5533c")
        self.mesh = polydata(case.liver_surface)
        self.mesh.point_data[SCALARS] = np.zeros(self.mesh.n_points)
        self.actor = plotter.add_mesh(self.mesh, color=self.colour, smooth_shading=True, specular=0.3, name="liver",
                                      scalars=SCALARS, show_scalar_bar=False)
        self.actor.mapper.scalar_visibility = False
        self._style = None
        # The CT shape: where the liver started, so any movement shows against it
        self.ct_actor = plotter.add_mesh(polydata(case.liver_surface), style="wireframe", color=WIREFRAME_COLOUR,
                                         opacity=0.15, line_width=1, name="liver CT shape", pickable=False)

    def actors(self) -> dict[str, object]:
        return {"liver": self.actor, "liver CT shape": self.ct_actor}

    def update(self, positions: np.ndarray, colouring: Colouring | None = None) -> None:
        """New liver surface positions (patient frame, same vertex order as the case's liver surface) and colours."""
        self.mesh.points[:] = positions
        if colouring is not None:
            self.set_colouring(colouring)
        self.mesh.Modified()

    def set_colouring(self, c: Colouring) -> bool:
        """Show this colouring; True if its scale or categories changed (the legend must be redrawn)."""
        mapper = self.actor.mapper
        if c.scalars is None:
            mapper.scalar_visibility = False
            changed, self._style = self._style is not None, None
            return changed
        self.mesh.point_data[SCALARS][:] = c.scalars
        style = (c.title, c.cmap, tuple(c.clim), c.categories)
        if style != self._style:
            mapper.lookup_table = lookup_table(c)
            mapper.scalar_range = mapper.lookup_table.scalar_range
            mapper.interpolate_before_map = not c.categories       # categories blend as colours, not as numbers
            self._style = style
            mapper.scalar_visibility = True
            return True
        mapper.scalar_visibility = True
        return False

    def set_ct_shape_visible(self, on: bool) -> None:
        self.ct_actor.SetVisibility(on)
