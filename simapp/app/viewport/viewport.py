"""The 3D view: a PyVista QtInteractor showing one case on its bed, with layers, the cut-away, camera views, the live
liver (coloured by a chosen quantity), the modules' overlays and the laparoscope (Camera tab: what it sees, and a
view through it).

Every actor holds patient-frame coordinates; one patient-to-room matrix (frames.patient_to_room) places them all in
the room. Tilting the table (display mode A) only changes that matrix, the cut-away plane and the camera.
"""
from __future__ import annotations

import numpy as np
import vtk

from simapp.app.viewport import colormaps, frames
from simapp.app.viewport.anatomy import add_anatomy
from simapp.app.viewport.camera_layer import CameraLayer
from simapp.app.viewport.layers import OPENED_BY_CUTAWAY, visible_by_default
from simapp.app.viewport.liver import LiverView
from simapp.app.viewport.overlays import OverlayLayer
from simapp.domain import camera as cam
from simapp.domain.geometry import vertex_areas
from simapp.domain.types import Mesh, PreparedCase

BACKGROUND = ("#f4f3ef", "#d9dde2")      # bottom, top
VIEW_ANGLE = 30.0                        # degrees
PREVIEW_WIDTH = 320                      # pixels across, for what the laparoscope sees in the window


class Viewport:
    def __init__(self, parent=None, off_screen: bool = False):
        from pyvistaqt import QtInteractor
        self.plotter = QtInteractor(parent, off_screen=off_screen)
        self.plotter.set_background(BACKGROUND[0], top=BACKGROUND[1])
        self.plotter.enable_anti_aliasing("fxaa")
        self.plotter.enable_depth_peeling(number_of_peels=4)
        self.plotter.camera.view_angle = VIEW_ANGLE
        self.case: PreparedCase | None = None
        self.liver: LiverView | None = None
        self.overlays: OverlayLayer | None = None
        self.actors: dict[str, object] = {}
        self.tilt = (0.0, 0.0)             # head-up, left-down (degrees), from the patient position settings
        self.table_tilts = True            # display mode A (default); False = B, patient fixed
        self.view = "surgeon"
        self.colourings = colormaps.default_options()
        self.colour_by = self.colourings[0]
        self.colour_options = colormaps.Options()
        self.frame = None
        self.colouring: colormaps.Colouring | None = None      # what the liver shows now
        self._cut = vtk.vtkPlane()
        self._cut_height: float | None = None
        self._radius = 0.4
        self._rotation = frames.FLAT
        self._preset_camera = None         # the camera as the last view preset left it
        self._legend = None                # what the legend shows now
        self.mode = "live"                 # or "snapshot": a stored state is shown instead of the live liver
        self.surface_view: LiverView | None = None
        self._hidden_live: dict[str, bool] = {}
        self.on_legend = lambda colouring: None   # categories are listed by the window, not drawn in 3D
        self.laparoscope_values = dict(cam.DEFAULTS)
        self.show_camera = False           # draw the laparoscope
        self.looking = False               # the view is through the laparoscope
        self.camera: cam.Camera | None = None
        self.camera_seen: np.ndarray | None = None
        self.skin: cam.FrontSkin | None = None
        self.camera_layer = CameraLayer(self.plotter)
        self._snapshot_mesh: Mesh | None = None
        self.on_camera = lambda camera, seen_share: None

    @property
    def widget(self):
        return self.plotter.interactor

    # -- case ---------------------------------------------------------------------------------------------------
    def show_case(self, case: PreparedCase) -> None:
        self.back_to_live(render=False)
        self.colour_options.reference = None
        if self.overlays:
            self.overlays.clear()
        self.plotter.clear_actors()
        self.camera_layer.actors = []
        self._remove_legend()
        self.case, self.frame = case, None
        self.skin = cam.FrontSkin.of(case.anatomy["skin"].vertices) if "skin" in case.anatomy else None
        self.looking = False
        self.plotter.camera.view_angle = VIEW_ANGLE
        self.actors = add_anatomy(self.plotter, case)
        self.liver = LiverView.of_case(self.plotter, case)
        self.actors.update(self.liver.actors())
        self.overlays = OverlayLayer(self.plotter, case.liver_surface.vertices)
        for name, actor in self.actors.items():
            actor.SetVisibility(visible_by_default(name))
        for name in OPENED_BY_CUTAWAY & self.actors.keys():
            self.actors[name].mapper.AddClippingPlane(self._cut)
        pts = [m.vertices for m in case.anatomy.values()] or [case.liver_surface.vertices]
        self._radius = float(max(np.linalg.norm(p, axis=1).max() for p in pts))
        lo, hi = self.cutaway_range()
        self._cut_height = min(max(0.0, lo), hi)   # default: opened down to the liver's centre (patient y = 0)
        self._preset_camera = None
        self._apply_rotation()                    # also places the camera at the current view
        self._recolour()

    def layer_names(self) -> list[str]:
        return [n for n in self.actors if n != "liver CT shape"]

    def set_layer_visible(self, name: str, on: bool) -> None:
        self.actors[name].SetVisibility(on)
        self.plotter.render()

    def set_ct_shape_visible(self, on: bool) -> None:
        if self.liver:
            self.liver.set_ct_shape_visible(on)
            self.plotter.render()

    # -- simulation frames --------------------------------------------------------------------------------------
    def show_frame(self, frame) -> None:
        """Draw a published Frame: liver shape and colours, overlays."""
        if self.case is None:
            return
        self.frame = frame
        self._recolour(render=False)
        if self.overlays is not None:
            self.overlays.update(frame.overlays, frame.overlay_names)
        self.plotter.render()

    def positions(self) -> np.ndarray:
        f = self.frame
        if f is None or f.surface_positions is None:
            return self.case.liver_surface.vertices
        return f.surface_positions

    def set_colour_by(self, key: str) -> None:
        self.colour_by = next(c for c in self.colourings if c.key == key)
        self._recolour()

    def set_auto_scale(self, on: bool) -> None:
        self.colour_options.auto_scale = on
        self._recolour()

    def highlight_region(self, name: str) -> None:
        """Single out one support region (switches the colouring to support regions); "" ends it."""
        self.colour_options.highlight = name
        if name:
            self.colour_by = next(c for c in self.colourings if c.key == "supports")
        self._recolour()

    def set_overlay_visible(self, name: str, on: bool) -> None:
        if self.overlays:
            self.overlays.set_visible(name, on)
            self.plotter.render()

    def set_reference(self, positions: np.ndarray | None) -> None:
        """Measure the live displacement from this shape (a snapshot on the same mesh); None: from the CT shape."""
        self.colour_options.reference = positions
        self._recolour()

    def _recolour(self, render: bool = True) -> None:
        if self.liver is None:
            return
        self._update_camera()
        self.colour_options.seen = self.camera_seen if self.mode == "live" else None
        c = self.colour_by.colouring(self.case, self.positions(), self.frame, self.colour_options)
        self.colouring = c
        self.liver.update(self.positions(), c)
        if self.mode == "live":                   # while a snapshot is shown, the legend is the snapshot's
            self._show_legend(c, self.liver.actor.mapper)
        if render:
            self.plotter.render()

    # -- snapshots ----------------------------------------------------------------------------------------------
    def show_surface(self, mesh: Mesh, colouring: colormaps.Colouring, outline: Mesh | None = None) -> None:
        """Show a stored liver shape (a snapshot) instead of the live liver, coloured, with an optional second
        shape as a faint wireframe. The live simulation carries on unseen until back_to_live()."""
        self._remove_surface()
        if self.mode == "live":
            self._hidden_live = {n: bool(a.GetVisibility()) for n, a in self.liver.actors().items()}
        for a in self.liver.actors().values():
            a.SetVisibility(False)
        self.surface_view = LiverView(self.plotter, mesh, self.liver.colour, name="snapshot", outline=outline,
                                      outline_name="snapshot outline")
        self._snapshot_mesh = mesh
        self.surface_view.set_colouring(colouring)
        m = frames.homogeneous(self._rotation)
        for a in self.surface_view.actors().values():
            a.user_matrix = m
        self.mode = "snapshot"
        self._show_legend(colouring, self.surface_view.actor.mapper, force=True)
        self._update_camera()                      # the laparoscope looks at the liver on screen
        self.plotter.render()

    def back_to_live(self, render: bool = True) -> None:
        if self.mode != "snapshot":
            return
        self._remove_surface()
        for name, visible in self._hidden_live.items():
            self.liver.actors()[name].SetVisibility(visible)
        self.mode = "live"
        self._legend = "stale"                    # redraw the live legend
        self._recolour(render)

    def _remove_surface(self) -> None:
        if self.surface_view is not None:
            self.surface_view.remove()
            self.surface_view = None
        self._snapshot_mesh = None

    # -- the laparoscope ------------------------------------------------------------------------------------------
    def set_laparoscope(self, values: dict) -> None:
        self.laparoscope_values = {**cam.DEFAULTS, **values}
        self._recolour()

    def set_camera_visible(self, on: bool) -> None:
        self.show_camera = on
        self._recolour()

    def look_through(self) -> None:
        """See what the laparoscope sees (any view button returns to the usual views)."""
        if self.case is None:
            return
        self.looking = True
        self._recolour()

    def _shown_surface(self) -> tuple[np.ndarray, np.ndarray]:
        if self.mode == "snapshot" and self._snapshot_mesh is not None:
            return self._snapshot_mesh.vertices, self._snapshot_mesh.triangles
        return self.positions(), self.case.liver_surface.triangles

    def _update_camera(self) -> None:
        """Place the laparoscope on the liver shown now, and find what it sees, if anything needs it."""
        if self.case is None or not (self.show_camera or self.looking or self.colour_by.key == "camera"):
            self.camera, self.camera_seen = None, None
            self.camera_layer.update(None)
            return
        v, t = self._shown_surface()
        self.camera = cam.laparoscope(v, t, self.laparoscope_values, self.skin)
        self.camera_seen = cam.seen_vertices(self.camera.resized(PREVIEW_WIDTH), v, t)
        self.camera_layer.update(self.camera if self.show_camera and not self.looking else None)
        areas = vertex_areas(v, t)
        self.on_camera(self.camera, float(areas[self.camera_seen].sum() / areas.sum()))
        if self.looking:
            self._look()

    def _look(self) -> None:
        r, c = self._rotation, self.camera
        self.plotter.camera_position = (tuple(r @ c.position), tuple(r @ c.target), tuple(r @ -c.axes[1]))
        self.plotter.camera.view_angle = c.vertical_fov_deg
        self.plotter.camera.clipping_range = (0.002, 3.0)

    def _show_legend(self, c: colormaps.Colouring, mapper, force: bool = False) -> None:
        key = None if c.scalars is None else (c.title, c.categories, tuple(c.clim))
        if key == self._legend and not force:
            return
        self._remove_legend()
        if c.scalars is not None and not c.categories:
            self.plotter.add_scalar_bar(c.title, mapper=mapper, n_labels=5, fmt="%.0f",
                                        vertical=True, position_x=0.88, position_y=0.08, height=0.4, width=0.05,
                                        color="#333333", title_font_size=14, label_font_size=12)
        self._legend = key
        self.on_legend(c)

    def _remove_legend(self) -> None:
        if self._legend is None:
            return
        for title in list(self.plotter.scalar_bars.keys()):
            self.plotter.remove_scalar_bar(title)
        self._legend = None

    # -- cut-away -----------------------------------------------------------------------------------------------
    def cutaway_range(self) -> tuple[float, float]:
        """Patient-frame y from the bed to the front-most skin (m): the heights the cut can be placed at."""
        case = self.case
        bed = case.landmarks.get("bed")
        lo = float(bed[1]) if bed is not None else -0.15
        front = [m.vertices[:, 1].max() for m in case.anatomy.values()] or [0.15]
        return lo, float(max(front))

    def set_cutaway(self, height: float | None) -> None:
        """Remove the front of the body above patient-frame y = height (m); None closes it."""
        self._cut_height = height
        self._update_cut()
        self.plotter.render()

    def _update_cut(self) -> None:
        h = self._cut_height if self._cut_height is not None else 10.0       # far in front: nothing is cut
        origin, normal = frames.cut_plane(self.rotation(), h)
        self._cut.SetOrigin(*origin)
        self._cut.SetNormal(*normal)

    # -- table and camera ---------------------------------------------------------------------------------------
    def rotation(self) -> np.ndarray:
        return frames.patient_to_room(*self.tilt) if self.table_tilts else frames.FLAT

    def set_tilt(self, head_up_deg: float, left_down_deg: float) -> None:
        tilt = (float(head_up_deg), float(left_down_deg))
        if tilt != self.tilt:
            self.tilt = tilt
            self._apply_rotation()

    def set_table_tilts(self, on: bool) -> None:
        self.table_tilts = on
        self._apply_rotation()

    def set_view(self, name: str) -> None:
        if self.looking:                           # back from the laparoscope's view
            self.looking = False
            self.plotter.camera.view_angle = VIEW_ANGLE
            self._recolour(render=False)
        self.view = name
        distance = self._radius / np.sin(np.radians(VIEW_ANGLE / 2)) * 0.85
        self.plotter.camera_position = frames.camera(frames.VIEWS[name], self.rotation(), np.zeros(3), distance)
        self.plotter.reset_camera_clipping_range()
        self._preset_camera = self._camera()
        self.plotter.render()

    def _camera(self):
        return tuple(np.round(np.concatenate([np.ravel(v) for v in self.plotter.camera_position]), 9))

    def _apply_rotation(self) -> None:
        old, new = self._rotation, self.rotation()
        self._rotation = new
        m = frames.homogeneous(new)
        for actor in self.actors.values():
            actor.user_matrix = m
        if self.overlays is not None:
            self.overlays.set_matrix(m)
        self.camera_layer.set_matrix(m)
        if self.surface_view is not None:
            for a in self.surface_view.actors().values():
                a.user_matrix = m
        self._update_cut()
        if self.looking and self.camera is not None:                          # still through the laparoscope
            self._look()
            self.plotter.render()
        elif self._preset_camera is None or self._camera() == self._preset_camera:
            self.set_view(self.view)                                          # views follow the bed
        else:                                                                 # the user moved the camera: turn it
            delta = new @ old.T                                               # with the bed, room up kept up
            pos, focus, up = (np.asarray(v, float) for v in self.plotter.camera_position)
            pos, focus = delta @ pos, delta @ focus
            d = (pos - focus) / np.linalg.norm(pos - focus)
            level = frames.ROOM_UP - d * (frames.ROOM_UP @ d)
            up = level / np.linalg.norm(level) if np.linalg.norm(level) > 0.2 else delta @ up
            self.plotter.camera_position = (tuple(pos), tuple(focus), tuple(up))
            self.plotter.reset_camera_clipping_range()
            self.plotter.render()

    def close(self) -> None:
        self.plotter.close()
