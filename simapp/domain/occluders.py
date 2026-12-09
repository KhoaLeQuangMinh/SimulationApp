"""What can stand between the laparoscope and the liver in surgery, for training data (pure numpy).

The simulation moves the liver only; the other organs are where the CT shows them, before the CO2 and the tilt. So
each training view places them by simple rules, drawn at random within ranges:

- gallbladder: attached to the liver, it moves with the liver around it (the best rigid fit of the liver's nearby
  tetrahedral nodes); sometimes absent (removed before, or already taken out).
- stomach, colon, small bowel, duodenum: from their CT position they slide downhill with the tilt (gravity along the
  patient's back) and sink away from the lifted front wall, each by its own random amount (the retroperitoneal
  duodenum hardly moves); each is sometimes left out (out of view, packed away).
- abdominal wall: the CT's muscle-and-bone layer, its soft front part lifted by the CO2 (the ribs, sternum and
  costal cartilages do not lift, with a smooth change between). It hides the top of the liver under the ribs.
- falciform ligament: a thin sheet in the patient's midline plane from the liver's front surface to the lifted front
  wall, its free lower edge the round ligament from the umbilical notch to the umbilicus. Present in some views
  (before it is divided); otherwise a short stump of round ligament hangs from the notch.

Patient frame: x toward the patient's right, y front, z head; metres. The rules and ranges are assumptions, not
measurements: they make the views less clean than PIVOTS's (which have no occluders), not a model of the organs.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from simapp.domain.deform import rigid_fit
from simapp.domain.geometry import orient_outward, vertex_normals
from simapp.domain.gravity import gravity_direction
from simapp.domain.types import Mesh

# Organ -> (largest slide downhill, largest sink away from the front wall), m
BOWEL: dict[str, tuple[float, float]] = {
    "stomach": (0.02, 0.015),
    "colon": (0.03, 0.02),
    "small bowel": (0.05, 0.03),
    "duodenum": (0.005, 0.003),
}
WALL = "body wall (muscle)"
BONES = "ribs + sternum"
PART_IDS = {"gallbladder": 1, "stomach": 2, "colon": 3, "small bowel": 4, "duodenum": 5, "wall": 6,
            "falciform": 7, "round ligament": 8}


@dataclass(frozen=True)
class OccluderRanges:
    gallbladder_absent: float = 0.1
    bowel_absent: float = 0.15                             # chance each of stomach, colon, small bowel is left out
    bowel: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(BOWEL))
    jitter: float = 0.003                                  # m, sd, any organ
    falciform_intact: float = 0.4                          # chance the falciform ligament is still there
    falciform_offset: float = 0.008                        # m, sd: its plane from the umbilicus' left-right position
    round_ligament_radius: tuple[float, float] = (0.003, 0.005)
    stump_length: tuple[float, float] = (0.015, 0.04)      # m: the round ligament's stump once divided
    rib_margin: tuple[float, float] = (0.005, 0.025)       # m: the wall lifts fully this far from the ribs


@dataclass
class Occluders:
    parts: dict[str, Mesh]                                  # name -> mesh, patient frame
    settings: dict

    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All parts as one mesh: vertices, triangles, and each triangle's part id (PART_IDS)."""
        vs, ts, ids, n = [], [], [], 0
        for name, m in self.parts.items():
            vs.append(m.vertices)
            ts.append(np.asarray(m.triangles) + n)
            ids.append(np.full(len(m.triangles), PART_IDS.get(name, 99)))
            n += len(m.vertices)
        if not vs:
            return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int)
        return np.concatenate(vs), np.concatenate(ts), np.concatenate(ids)


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def lifted_wall(wall: Mesh, bones: Mesh | None, lift: float, liver: np.ndarray, rib_margin: tuple[float, float]
                ) -> Mesh:
    """The front of the muscle-and-bone wall around the liver, lifted by the CO2: by `lift` (+y) where it is soft,
    not at all over the ribs and sternum, and only on the front half of the body."""
    v = np.asarray(wall.vertices, float)
    lo, hi = liver.min(0), liver.max(0)
    centre_y = float(liver[:, 1].mean())
    keep = (v[:, 2] > lo[2] - 0.18) & (v[:, 2] < hi[2] + 0.06) & (v[:, 1] > centre_y - 0.03)
    tri = np.asarray(wall.triangles)
    tri = tri[keep[tri].all(1)]
    used = np.unique(tri)
    index = np.full(len(v), -1)
    index[used] = np.arange(len(used))
    v = v[used]
    weight = smoothstep(v[:, 1] - centre_y, 0.0, 0.03)
    if bones is not None and len(bones.vertices):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(bones.vertices).query(v)
        weight = weight * smoothstep(d, *rib_margin)
    return Mesh(v + np.outer(weight * lift, [0.0, 1.0, 0.0]), index[tri])


def carried(points: np.ndarray, nodes_rest: np.ndarray, nodes_moved: np.ndarray, radius: float = 0.05) -> np.ndarray:
    """Points moved rigidly with the liver around them (the best rigid fit of the nodes within `radius`)."""
    centre = points.mean(0)
    near = np.linalg.norm(nodes_rest - centre, axis=1) < radius
    if near.sum() < 10:
        near = np.argsort(np.linalg.norm(nodes_rest - centre, axis=1))[:50]
    r, t = rigid_fit(nodes_rest[near], nodes_moved[near])
    return points @ r.T + t


def _tube(a: np.ndarray, b: np.ndarray, radius: float, sides: int = 8) -> Mesh:
    """A closed-sided tube (no caps) from a to b."""
    d = b - a
    length = np.linalg.norm(d)
    d = d / length
    u = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = radius * (np.outer(np.cos(ang), u) + np.outer(np.sin(ang), w))
    v = np.concatenate([a + ring, b + ring])
    i = np.arange(sides)
    j = (i + 1) % sides
    tri = np.concatenate([np.stack([i, j, i + sides], 1), np.stack([j, j + sides, i + sides], 1)])
    return Mesh(v, tri)


def _sheet(lower: np.ndarray, upper: np.ndarray, rows: int = 6) -> Mesh:
    """A strip of triangles between two polylines of the same length (lower[k] to upper[k])."""
    n = len(lower)
    s = np.linspace(0.0, 1.0, rows + 1)
    v = (lower[None] * (1 - s[:, None, None]) + upper[None] * s[:, None, None]).reshape(-1, 3)
    r, c = np.meshgrid(np.arange(rows), np.arange(n - 1), indexing="ij")
    a = (r * n + c).ravel()
    tri = np.concatenate([np.stack([a, a + 1, a + n], 1), np.stack([a + 1, a + n + 1, a + n], 1)])
    return Mesh(v, tri)


def _up_to_wall(points: np.ndarray, wall: Mesh, fallback: float) -> np.ndarray:
    """Where a ray straight forward (+y) from each point first meets the wall (or `fallback` m above the point)."""
    from simapp.domain.ports import hits
    out = points.copy()
    for k, p in enumerate(points):
        t = hits(p, np.array([0.0, 1.0, 0.0]), wall.vertices, wall.triangles)
        out[k, 1] += t[0] if len(t) else fallback
    return out


def falciform(liver: tuple[np.ndarray, np.ndarray], x_plane: float, umbilicus: np.ndarray, wall: Mesh,
              lift: float, radius: float) -> tuple[dict[str, Mesh], np.ndarray | None]:
    """The falciform ligament (a sheet from the liver's front surface up to the lifted wall, in the plane
    x = x_plane) and the round ligament in its free edge, from the umbilical notch to the umbilicus; and the notch
    (the lowest point of the ligament's line on the liver)."""
    v, t = np.asarray(liver[0], float), orient_outward(*liver)
    n = vertex_normals(v, t)
    band = np.flatnonzero((np.abs(v[:, 0] - x_plane) < 0.006) & (n[:, 1] > 0.15))
    if len(band) < 5:
        return {}, None
    zs = np.arange(v[band, 2].min(), v[band, 2].max(), 0.005)
    attach = []
    for z in zs:                                      # the front-most liver point of the band at each height
        near = band[np.abs(v[band, 2] - z) < 0.004]
        if len(near):
            attach.append([x_plane, v[near, 1].max(), z])
    if len(attach) < 3:
        return {}, None
    attach = np.array(attach)
    notch = attach[0]
    umb = np.array([x_plane, umbilicus[1] + lift, umbilicus[2]])
    k = max(2, int(np.linalg.norm(notch - umb) / 0.005))
    edge = notch + np.linspace(0, 1, k)[:, None] * (umb - notch)          # the free edge, notch -> umbilicus
    edge = edge[::-1]                                                     # from the umbilicus up to the notch
    lower = np.concatenate([edge[:-1], attach])
    upper = _up_to_wall(lower, wall, fallback=0.04)
    return {"falciform": _sheet(lower, upper), "round ligament": _tube(notch, umb, radius)}, notch


def place(rng: np.random.Generator, anatomy: Mapping[str, Mesh], liver: tuple[np.ndarray, np.ndarray],
          nodes_rest: np.ndarray, nodes_moved: np.ndarray, head_up: float, left_down: float, lift: float,
          umbilicus: np.ndarray, ranges: OccluderRanges = OccluderRanges()) -> Occluders:
    """The occluders of one view, around the deformed liver (`liver`: its surface; nodes: the simulation's
    tetrahedral nodes before and after)."""
    parts: dict[str, Mesh] = {}
    settings: dict = {"present": {}, "shift_m": {}}

    def jitter() -> np.ndarray:
        return rng.normal(0.0, ranges.jitter, 3)

    if "gallbladder" in anatomy and rng.random() >= ranges.gallbladder_absent:
        gb = anatomy["gallbladder"]
        parts["gallbladder"] = Mesh(carried(gb.vertices, nodes_rest, nodes_moved) + jitter(), gb.triangles)
    settings["present"]["gallbladder"] = "gallbladder" in parts

    g = gravity_direction(head_up, left_down)
    downhill = np.array([g[0], 0.0, g[2]])                # along the back: the tilt's pull
    for name, (slide, sink) in ranges.bowel.items():
        if name not in anatomy:
            continue
        if name != "duodenum" and rng.random() < ranges.bowel_absent:
            settings["present"][name] = False
            continue
        shift = downhill * rng.uniform(0, slide) / max(np.linalg.norm(downhill), 0.05) * \
            min(1.0, np.linalg.norm(downhill) / 0.5) + np.array([0.0, -rng.uniform(0, sink), 0.0]) + jitter()
        parts[name] = Mesh(anatomy[name].vertices + shift, anatomy[name].triangles)
        settings["present"][name] = True
        settings["shift_m"][name] = shift

    if WALL in anatomy:
        wall = lifted_wall(anatomy[WALL], anatomy.get(BONES), lift, np.asarray(liver[0]), ranges.rib_margin)
        parts["wall"] = wall
        x_plane = float(umbilicus[0] + rng.normal(0.0, ranges.falciform_offset))
        radius = float(rng.uniform(*ranges.round_ligament_radius))
        intact = rng.random() < ranges.falciform_intact
        settings["falciform_intact"] = bool(intact)
        lig, notch = falciform(liver, x_plane, umbilicus, wall, lift, radius)
        if lig:
            if intact:
                parts.update(lig)
            else:                                         # divided: a stump hanging from the notch
                parts["round ligament"] = _tube(notch, notch + g * rng.uniform(*ranges.stump_length), radius)
        settings["falciform_plane_x_m"] = x_plane
    settings["wall_lift_m"] = lift
    return Occluders(parts, settings)
