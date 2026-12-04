"""Colour the liver by a quantity (docs/PLAN.md, section 9). One fixed scale per quantity, so runs are comparable;
"auto scale" fits the scale to the current values instead.

Each option turns (case, current positions, frame) into a Colouring: scalars per surface vertex plus how to show
them. Categorical options give each category one fixed colour (the same region is always the same colour).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from simapp.domain.types import PreparedCase
from simapp.engine.modules.support import AUTOMATIC

# Categorical colours (Tableau 10, in fixed order); grey is kept for "none"
PALETTE = ("#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f",
           "#17becf")
NONE_GREY = "#cfcfcf"
SEEN_ORANGE = PALETTE[1]
DISPLACEMENT_MAX_MM = 20.0
DIFFERENCE_MAX_MM = 10.0


@dataclass(frozen=True)
class Colouring:
    scalars: np.ndarray | None                   # per surface vertex; None = the plain liver colour
    clim: tuple[float, float] = (0.0, 1.0)
    cmap: str = "viridis"
    title: str = ""
    categories: tuple[tuple[str, str], ...] = ()  # (label, colour); then scalars are category indices


@dataclass
class Options:
    auto_scale: bool = False
    highlight: str = ""                          # support region to single out ("" = all)
    reference: np.ndarray | None = None          # displacement from this shape (a snapshot) instead of the CT shape
    seen: np.ndarray | None = None               # (n,) the vertices the laparoscope sees (Camera tab)


def displacement_colouring(positions: np.ndarray, start: np.ndarray, auto: bool, title: str) -> Colouring:
    d = np.linalg.norm(positions - start, axis=1) * 1000.0
    top = max(float(np.percentile(d, 99)), 1.0) if auto else DISPLACEMENT_MAX_MM
    return Colouring(d, (0.0, top), "viridis", title)


def difference_colouring(per_point_m: np.ndarray, auto: bool, title: str) -> Colouring:
    """A difference between two shapes: its own colour map and scale, so it is never mistaken for movement."""
    d = per_point_m * 1000.0
    top = max(float(np.percentile(d, 99)), 0.5) if auto else DIFFERENCE_MAX_MM
    return Colouring(d, (0.0, top), "plasma", title)


def region_colour(name: str) -> str:
    """The fixed colour of a support region (the automatic ones in their standard order)."""
    order = AUTOMATIC.index(name) if name in AUTOMATIC else len(AUTOMATIC) + sum(map(ord, name))
    return PALETTE[order % len(PALETTE)]


class Plain:
    key, label = "plain", "Plain"

    def colouring(self, case, positions, frame, options) -> Colouring:
        return Colouring(None)


class Displacement:
    key, label = "displacement", "Displacement (from the CT shape, or the reference)"

    def colouring(self, case, positions, frame, options) -> Colouring:
        ref = options.reference
        if ref is not None and len(ref) == len(positions):
            return displacement_colouring(positions, ref, options.auto_scale, "From the reference (mm)")
        return displacement_colouring(positions, case.liver_surface.vertices, options.auto_scale,
                                      "Displacement (mm)")


class ContactClass:
    key, label = "contact", "What it touches on the CT"

    def colouring(self, case, positions, frame, options) -> Colouring:
        names = case.labels.names
        colours = [NONE_GREY if n == "free surface" else PALETTE[i % len(PALETTE)] for i, n in enumerate(names)]
        used = sorted(set(case.labels.classes.tolist()))
        index = {c: i for i, c in enumerate(used)}                  # only the classes this liver has
        scalars = np.array([index[c] for c in case.labels.classes], float)
        return Colouring(scalars, (0, max(len(used) - 1, 1)), title="Touches on the CT",
                         categories=tuple((names[c], colours[c]) for c in used))


@dataclass
class SupportRegions:
    key: str = "supports"
    label: str = "Support regions"
    _members: dict[str, np.ndarray] = field(default_factory=dict)
    _case_id: int | None = None

    def members(self, case: PreparedCase) -> dict[str, np.ndarray]:
        """Which surface vertices each region covers (a vertex within one edge length of the region's points)."""
        if self._case_id != id(case):
            s = case.liver_surface
            edges = s.vertices[s.triangles] - s.vertices[np.roll(s.triangles, 1, axis=1)]
            reach = float(np.linalg.norm(edges, axis=2).mean())
            self._members = {}
            for r in case.support_regions.regions:
                d, _ = cKDTree(r.patch.points).query(s.vertices)
                self._members[r.name] = d <= reach
            self._case_id = id(case)
        return self._members

    def colouring(self, case, positions, frame, options) -> Colouring:
        members = self.members(case)
        values = frame.values if frame is not None else {}
        shown = [r for r in case.support_regions.regions
                 if (options.highlight == r.name) or
                 (not options.highlight and values.get(f"support.{r.name}.enabled", r.enabled))]
        scalars = np.zeros(len(case.liver_surface.vertices))
        categories = [("not a support region", NONE_GREY)] + [(r.name.replace("_", " "), region_colour(r.name))
                                                               for r in shown]
        for i, r in reversed(list(enumerate(shown, start=1))):    # earlier regions win where they overlap
            scalars[members[r.name]] = i
        return Colouring(scalars, (0, max(len(categories) - 1, 1)), title="Support regions",
                         categories=tuple(categories))


class InContents:
    key, label = "contents", "Held up by the contents / in gas"

    def colouring(self, case, positions, frame, options) -> Colouring:
        dry = frame.diagnostics.get("dry") if frame is not None else None
        if dry is None or len(dry) != len(case.liver_surface.vertices):
            dry = np.zeros(len(case.liver_surface.vertices), bool)
        return Colouring(np.asarray(dry, float), (0, 1), title="Surroundings",
                         categories=(("held up by the contents", "#c9a27a"),
                                     ("not held up (in gas, or contents off)", "#6fa8dc")))


class SeenByCamera:
    key, label = "camera", "Seen by the camera"

    def colouring(self, case, positions, frame, options) -> Colouring:
        seen = options.seen
        if seen is None or len(seen) != len(positions):
            seen = np.zeros(len(positions), bool)
        return Colouring(np.asarray(seen, float), (0, 1), title="Camera",
                         categories=(("not seen by the camera", NONE_GREY), ("seen by the camera", SEEN_ORANGE)))


def default_options() -> list:
    return [Displacement(), ContactClass(), SupportRegions(), InContents(), SeenByCamera(), Plain()]
