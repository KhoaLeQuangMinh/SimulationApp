"""One training view of a deformed liver, as in surgery (pure numpy): a laparoscope through a port
(domain/ports.py), the organs and structures in the way (domain/occluders.py), and what it sees of the liver, in
the two forms the training export writes:

- PIVOTS's: the full-resolution surface's triangles whose corners the camera sees (now also hidden by occluders);
  noise is added later, as PIVOTS's pipeline does (domain/partial.py);
- a depth map's: the liver's pixels back-projected, with the errors of real depth pipelines (domain/depth_cloud.py).

A view is drawn again (camera and occluders) until the camera sees enough of the liver: a surgeon moves the scope
until the liver is in view.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from simapp.domain import camera as cam
from simapp.domain import depth_cloud as dc
from simapp.domain import occluders as oc
from simapp.domain import ports
from simapp.domain.partial import Surface, submesh
from simapp.domain.types import Mesh


@dataclass(frozen=True)
class ViewRanges:
    scope: ports.ScopeRanges = ports.ScopeRanges()
    occluders: oc.OccluderRanges = oc.OccluderRanges()
    depth: dc.DepthNoiseRanges = dc.DepthNoiseRanges()
    min_liver_share: float = 0.20           # of the image's pixels, at least (98.8% of P2I-LReg >= 20%)
    min_center_liver_share: float = 0.35    # of the centre 40% box, at least (rejects bowel blocking the lens)
    min_points: int = 300                   # the noisy depth cloud and PIVOTS's view, at least this many points
    min_surface_share: float = 0.03         # PIVOTS's view: at least this share of the liver's surface (by area)
    tries: int = 60


@dataclass(frozen=True)
class Body:
    """What a view needs of the case, besides the liver (patient frame)."""

    anatomy: Mapping[str, Mesh]
    skin: cam.FrontSkin
    umbilicus: np.ndarray
    ribs: np.ndarray | None = None          # points of the ribs and sternum (no ports on bone)


@dataclass
class View:
    placement: ports.Placement
    occluders: oc.Occluders
    depth_view: dc.DepthView
    seen: Surface                           # PIVOTS's partial surface (clean): seen triangles of the full surface
    depth_clean: Surface                    # the liver's pixels at their exact depth
    depth_noisy: Surface                    # ... as a depth pipeline gives them
    depth_mask: np.ndarray                  # (h, w) the noisy cloud's pixels
    depth_noise: dict
    tries: int = 1
    extra: dict = field(default_factory=dict)
    depth_noisy_map: np.ndarray | None = None   # (h, w) noisy depth map (m) after PCA scaling

    @property
    def camera(self) -> cam.Camera:
        return self.placement.camera

    def describe(self) -> dict:
        d = self.depth_view
        image = int(d.field.sum())
        return {**self.placement.describe(), "tries": self.tries, "occluders": self.occluders.settings,
                "liver_share_of_image": float(d.liver.sum() / max(image, 1)),
                "occluded_share_of_image": float(((d.part > 0) & d.field).sum() / max(image, 1)),
                "depth_noise": self.depth_noise}


def draw(rng: np.random.Generator, body: Body, liver_sim: tuple[np.ndarray, np.ndarray],
         liver_full: tuple[np.ndarray, np.ndarray], nodes_rest: np.ndarray, nodes_moved: np.ndarray,
         head_up: float, left_down: float, ranges: ViewRanges = ViewRanges(),
         ct_range: float | None = None) -> View:
    """A view of the deformed liver: `liver_sim` is the simulation's surface (for placing the scope and the
    ligament), `liver_full` the full-resolution surface (what is seen); nodes: the simulation's tetrahedral nodes
    before and after the deformation (the gallbladder moves with them)."""
    fv, ft = np.asarray(liver_full[0], float), np.asarray(liver_full[1])
    full_area = Surface(fv, ft).area
    for k in range(1, ranges.tries + 1):
        lift = float(rng.uniform(*ranges.scope.wall_lift))
        occ = oc.place(rng, body.anatomy, liver_sim, nodes_rest, nodes_moved, head_up, left_down, lift,
                       body.umbilicus, ranges.occluders)
        wall = occ.parts.get("wall")
        try:
            placement = ports.place_scope(rng, liver_sim, body.umbilicus, body.skin,
                                          None if wall is None else (wall.vertices, wall.triangles), body.ribs,
                                          ranges.scope, lift=lift)
        except ValueError:
            continue
        camera = placement.camera
        ov, ot, oid = occ.mesh()
        dv = dc.view(camera, (fv, ft), (ov, ot, oid))
        if dv.liver.sum() < ranges.min_liver_share * dv.field.sum():
            continue
        if ranges.min_center_liver_share > 0.0:
            h, w = dv.liver.shape
            ch0, ch1 = int(h * 0.3), int(h * 0.7)
            cw0, cw1 = int(w * 0.3), int(w * 0.7)
            if dv.liver[ch0:ch1, cw0:cw1].mean() < ranges.min_center_liver_share:
                continue
        seen_tri = cam.seen_triangles(camera, fv, ft, occluders=(ov, ot), depth=dv.depth)
        seen = submesh(fv, ft, seen_tri)
        if len(seen.vertices) < ranges.min_points or seen.area < ranges.min_surface_share * full_area:
            continue
        noisy, mask, noise, z_noisy = dc.noisy_cloud(camera, dv, rng, ranges.depth, ct_range=ct_range,
                                                     return_depth=True)
        if len(noisy.vertices) < ranges.min_points:
            continue
        return View(placement, occ, dv, seen, dc.clean_cloud(camera, dv, ranges.depth), noisy, mask, noise, k,
                    depth_noisy_map=z_noisy)
    raise ValueError(f"no view of the liver in {ranges.tries} tries: the organs or the wall hide it from every port")
