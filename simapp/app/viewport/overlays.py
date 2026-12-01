"""Draws the modules' OverlaySpecs (what to draw) as actors (how): the gravity arrow, the gas level and region, the
port. Specs are in the patient frame; the viewport gives every actor the same patient-to-room matrix.

A frame carries only the overlays that changed; the layer keeps the rest and removes those no longer listed.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from simapp.engine.state import OverlaySpec

STYLE = {                                   # name -> label in the scene panel, shown by default
    "gravity": ("gravity arrow", True),
    "gas level": ("gas level", True),
    "gas region": ("gas region", True),
    "port (umbilicus)": ("port (umbilicus)", True),
}
MAX_POINTS = 6000                           # points drawn for a point cloud (the gas region has ~20,000)


class OverlayLayer:
    def __init__(self, plotter, liver_vertices: np.ndarray):
        self.plotter = plotter
        self.centre = liver_vertices.mean(0)
        self.vertices = liver_vertices
        self.actors: dict[str, object] = {}
        self.hidden: set[str] = {n for n, (_, on) in STYLE.items() if not on}
        self.matrix = np.eye(4)

    def update(self, changed: dict[str, OverlaySpec], names: tuple[str, ...]) -> None:
        for name in list(self.actors):
            if name not in names:
                self.plotter.remove_actor(self.actors.pop(name))
        for name, spec in changed.items():
            if name in names:
                self._draw(spec)

    def set_visible(self, name: str, on: bool) -> None:
        (self.hidden.discard if on else self.hidden.add)(name)
        if name in self.actors:
            self.actors[name].SetVisibility(on)

    def set_matrix(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        for a in self.actors.values():
            a.user_matrix = matrix

    def clear(self) -> None:
        for a in self.actors.values():
            self.plotter.remove_actor(a)
        self.actors.clear()

    def _draw(self, spec: OverlaySpec) -> None:
        mesh, style = self._geometry(spec)
        if mesh is None:
            return
        if spec.name in self.actors:
            self.plotter.remove_actor(self.actors.pop(spec.name))
        actor = self.plotter.add_mesh(mesh, name=f"overlay:{spec.name}", pickable=False, reset_camera=False, **style)
        actor.user_matrix = self.matrix
        actor.SetVisibility(spec.name not in self.hidden)
        self.actors[spec.name] = actor

    def _geometry(self, spec: OverlaySpec):
        d = spec.data
        if spec.kind == "arrow":                    # gravity: above the liver, pointing down along gravity
            g = np.asarray(d["direction"], float)
            g /= np.linalg.norm(g)
            top = float(((self.vertices - self.centre) @ -g).max())
            start = self.centre - g * (top + 0.14)
            arrow = pv.Arrow(start=start, direction=g, scale=0.11, tip_length=0.3, tip_radius=0.09,
                             shaft_radius=0.035)
            return arrow, dict(color="#2b2b2b", smooth_shading=True)
        if spec.kind == "plane":                    # gas level, centred over the liver
            n = np.asarray(d["normal"], float)
            p = np.asarray(d["point"], float)
            centre = self.centre - ((self.centre - p) @ n) * n
            return pv.Plane(center=centre, direction=n, i_size=0.35, j_size=0.35), dict(color="#3d85c6", opacity=0.16)
        if spec.kind == "points":
            pts = np.asarray(d["points"], float)
            if not len(pts):
                return None, None
            pts = pts[:: max(1, len(pts) // MAX_POINTS)]
            return pv.PolyData(pts), dict(color="#7fb3e6", opacity=0.35, style="points", point_size=3,
                                          render_points_as_spheres=False)
        if spec.kind == "marker":
            return pv.Sphere(radius=0.009, center=np.asarray(d["point"], float)), dict(color="#f2b705",
                                                                                       smooth_shading=True)
        return None, None
