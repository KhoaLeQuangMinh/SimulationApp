"""The laparoscope in the 3D view: its viewing pyramid out to the point it looks at (the far rectangle is the image's
edge there, with a tick on its top side), and the lens. Patient-frame geometry under the viewport's patient-to-room
matrix, like every other actor."""
from __future__ import annotations

import numpy as np
import pyvista as pv

from simapp.domain.camera import Camera

COLOUR = "#e8590c"


def pyramid(camera: Camera) -> pv.PolyData:
    corners = camera.frustum(camera.distance)                 # top left, top right, bottom right, bottom left
    top = (corners[0] + corners[1]) / 2.0
    tick = top + 0.15 * (corners[0] - corners[3])             # beyond the top edge: which way is up in the image
    points = np.vstack([camera.position, corners, tick, camera.target])
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1], [1, 5], [5, 2], [0, 6]]
    return pv.PolyData(points, lines=np.hstack([[2, a, b] for a, b in lines]))


class CameraLayer:
    def __init__(self, plotter):
        self.plotter = plotter
        self.actors: list = []
        self.matrix = np.eye(4)

    def update(self, camera: Camera | None) -> None:
        self.clear()
        if camera is None:
            return
        style = dict(color=COLOUR, pickable=False, reset_camera=False)
        self.actors = [self.plotter.add_mesh(pyramid(camera), line_width=2, name="camera:pyramid", **style),
                       self.plotter.add_mesh(pv.Sphere(radius=0.006, center=camera.position), name="camera:lens",
                                             smooth_shading=True, **style)]
        for a in self.actors:
            a.user_matrix = self.matrix

    def set_matrix(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        for a in self.actors:
            a.user_matrix = matrix

    def clear(self) -> None:
        for a in self.actors:
            self.plotter.remove_actor(a)
        self.actors = []
