"""A laparoscope put in through a port in the abdominal wall, as in laparoscopic liver surgery (pure numpy).

The window places its camera by two angles around the liver (domain/camera.py: laparoscope). For training data the
camera goes where a surgeon's would: a port is chosen among the usual sites for liver surgery (around the umbilicus,
the right and left upper abdomen, the epigastrium; with some jitter), on the front skin lifted by the CO2. The scope
goes in through the port toward a point on the liver; a 0 degree scope looks along its shaft, a 30 degree scope looks
30 degrees off it, turned by the light cable. The lens must be past the abdominal wall and not inside the liver.

The image keeps the front of the abdomen up (as the camera head is held), turned a little at random. The intrinsics
are drawn too: field of view, image shape, principal point, pixel aspect and, for some scopes, a round image field.
Lens distortion is not modelled: the images (and depth maps) are taken to be undistorted.

Patient frame throughout: x toward the patient's right, y front, z head; metres.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from simapp.domain.camera import Camera, FrontSkin, first_hit
from simapp.domain.geometry import orient_outward, vertex_normals

# Port sites: (toward the patient's right, toward the head) from the umbilicus, m; and how often each is the camera
# port. Laparoscopic liver resection: umbilical or supra-umbilical for most, a right paramedian or subcostal port for
# the right liver, left paramedian for the left lateral section, epigastric for the hilum.
PORT_SITES: dict[str, tuple[float, float, float]] = {
    "umbilical": (0.0, 0.0, 0.30),
    "supraumbilical": (0.0, 0.04, 0.15),
    "right_paramedian": (0.06, 0.05, 0.20),
    "left_paramedian": (-0.05, 0.06, 0.10),
    "epigastric": (0.0, 0.11, 0.08),
    "right_subcostal": (0.10, 0.11, 0.10),
    "right_flank": (0.14, 0.05, 0.07),
}
IMAGE_SHAPES = {"16:9": (960, 540), "4:3": (960, 720), "5:4": (900, 720)}
MIN_INSIDE = 0.005          # m: the lens at least this far past the inner abdominal wall
MIN_SHAFT = 0.03            # m: and at least this far in from the skin


@dataclass(frozen=True)
class IntrinsicsRanges:
    fov_deg: tuple[float, float] = (50.0, 72.0)           # across the image (matches P2I-LReg 51-68 deg, fx/W ~ 0.80)
    shapes: tuple[str, ...] = ("16:9", "4:3")
    principal_offset: float = 0.03                         # share of the width/height, at most (normal, sd = half)
    aspect: tuple[float, float] = (0.98, 1.02)             # fy / fx
    round_field: float = 0.0                               # P2I-LReg frames are full rectangular views
    field_radius: tuple[float, float] = (0.32, 0.55)       # unused when round_field=0.0


@dataclass(frozen=True)
class ScopeRanges:
    sites: Mapping[str, tuple[float, float, float]] = field(default_factory=lambda: dict(PORT_SITES))
    site_jitter: float = 0.012                             # m, sd, each direction on the skin
    wall_lift: tuple[float, float] = (0.05, 0.09)          # m: CO2 pneumoperitoneum wall lift (12-15 mmHg)
    distance: tuple[float, float] = (0.07, 0.20)           # m: lens to the point it looks at
    angled: float = 0.7                                    # chance of a 30 degree scope (else 0 degrees)
    scope_angle_deg: float = 30.0
    roll_deg: float = 20.0                                 # the image turned by up to this, either way
    intrinsics: IntrinsicsRanges = IntrinsicsRanges()


@dataclass(frozen=True)
class Placement:
    camera: Camera
    port: np.ndarray            # (3,) where the scope enters, on the lifted skin
    site: str
    scope_angle_deg: float
    wall_lift: float
    shaft_depth: float          # m from the port to the lens

    def describe(self) -> dict:
        c = self.camera
        return {"port_site": self.site, "port_m": self.port, "scope_angle_deg": self.scope_angle_deg,
                "wall_lift_m": self.wall_lift, "shaft_depth_m": self.shaft_depth, "fov_deg": c.fov_deg,
                "width_px": c.width, "height_px": c.height, "principal_px": [c.cx, c.cy], "aspect": c.aspect,
                "field_radius_px": c.field_radius}


def hits(origin: np.ndarray, ray: np.ndarray, vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Sorted distances (> 0) along a unit ray at which it crosses a triangle surface."""
    tri = np.asarray(triangles)
    a, b, c = (vertices[tri[:, i]] for i in range(3))
    e1, e2 = b - a, c - a
    p = np.cross(ray, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - a
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    w = (q @ ray) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-9)
    return np.sort(t[hit])


def rotate(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return v * np.cos(angle_rad) + np.cross(axis, v) * np.sin(angle_rad) + axis * (axis @ v) * (1 - np.cos(angle_rad))


def perpendicular(d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random unit vector perpendicular to the unit vector d."""
    a = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    return rotate(a, d, float(rng.uniform(0, 2 * np.pi)))


def image_axes(forward: np.ndarray, roll_deg: float) -> np.ndarray:
    """Rows right, down, forward: the front of the abdomen (patient +y) up in the image, or the head (+z) when
    looking straight down at the liver; then turned by roll_deg about the viewing direction."""
    up = np.array([0.0, 1.0, 0.0]) - forward * forward[1]
    if np.linalg.norm(up) < 0.3:
        up = np.array([0.0, 0.0, 1.0]) - forward * forward[2]
    up = rotate(up / np.linalg.norm(up), forward, np.radians(roll_deg))
    down = -up
    return np.stack([np.cross(down, forward), down, forward])


def draw_intrinsics(rng: np.random.Generator, r: IntrinsicsRanges) -> dict:
    shape = str(rng.choice(r.shapes))
    w, h = IMAGE_SHAPES[shape]
    off = np.clip(rng.normal(0.0, r.principal_offset / 2.0, 2), -r.principal_offset, r.principal_offset)
    radius = float(rng.uniform(*r.field_radius)) * w if rng.random() < r.round_field else None
    return {"fov_deg": float(rng.uniform(*r.fov_deg)), "width": w, "height": h, "image": shape,
            "principal": (w / 2.0 + off[0] * w, h / 2.0 + off[1] * h), "aspect": float(rng.uniform(*r.aspect)),
            "field_radius": radius}


def port_site(rng: np.random.Generator, ranges: ScopeRanges, umbilicus: np.ndarray, skin: FrontSkin, lift: float,
              avoid: np.ndarray | None = None) -> tuple[str, np.ndarray] | None:
    """A port: a site drawn by its weight, jittered, on the front skin lifted by `lift`; None if it lands beyond the
    body or on bone (`avoid`: points of the ribs and sternum)."""
    names = list(ranges.sites)
    weights = np.array([ranges.sites[n][2] for n in names], float)
    name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
    dx, dz, _ = ranges.sites[name]
    x, z = umbilicus[0] + dx + rng.normal(0, ranges.site_jitter), umbilicus[2] + dz + rng.normal(0, ranges.site_jitter)
    y = skin.at(np.array([[x, 0.0, z]]))[0]
    if np.isnan(y):
        return None
    port = np.array([x, y + lift, z])
    if avoid is not None and len(avoid) and np.min(np.linalg.norm(avoid - (port - [0, lift, 0]), axis=1)) < 0.012:
        return None
    return name, port


def place_scope(rng: np.random.Generator, liver: tuple[np.ndarray, np.ndarray], umbilicus: np.ndarray,
                skin: FrontSkin, wall: tuple[np.ndarray, np.ndarray] | None = None, ribs: np.ndarray | None = None,
                ranges: ScopeRanges = ScopeRanges(), lift: float | None = None, tries: int = 200) -> Placement:
    """A camera through a port, looking at a point of the liver it can reach. `liver`: its (deformed) surface,
    `wall`: the abdominal wall as the CO2 lifts it (the lens must be past it), `lift`: how far the CO2 lifts the
    skin (drawn from the ranges if None)."""
    lv, lt = np.asarray(liver[0], float), np.asarray(liver[1])
    lt = orient_outward(lv, lt)
    normals = vertex_normals(lv, lt)
    lift = float(rng.uniform(*ranges.wall_lift)) if lift is None else float(lift)
    for _ in range(tries):
        site = port_site(rng, ranges, umbilicus, skin, lift, ribs)
        if site is None:
            continue
        name, port = site
        # a point of the liver facing the port, which the port sees directly
        to_port = port - lv
        dist = np.linalg.norm(to_port, axis=1)
        cos = (normals * to_port).sum(1) / np.maximum(dist, 1e-9)
        facing = np.flatnonzero(cos > 0.4)                 # seen from the port, not too obliquely
        if not len(facing):
            continue
        t_idx = int(rng.choice(facing, p=cos[facing] / cos[facing].sum()))
        target = lv[t_idx]
        d_full = float(dist[t_idx])
        ray = (target - port) / d_full
        first = first_hit(port, ray, lv, lt)
        if first is None or np.linalg.norm(first - target) > 0.003:
            continue
        d = float(rng.uniform(*ranges.distance))
        beta = np.radians(ranges.scope_angle_deg) if rng.random() < ranges.angled else 0.0
        if d > d_full - MIN_SHAFT:
            continue
        if beta > 0:
            # the triangle port P, lens L, target T: the angle at L is 180 - beta, so |LT| = |PT| sin(a) / sin(beta)
            alpha = float(np.arcsin(d * np.sin(beta) / d_full))
            depth = d_full * np.sin(beta - alpha) / np.sin(beta)
            shaft = rotate(ray, perpendicular(ray, rng), alpha)
        else:
            depth, shaft = d_full - d, ray
        lens = port + depth * shaft
        if depth < MIN_SHAFT:
            continue
        if wall is not None:
            through = hits(port - 0.05 * shaft, shaft, *wall) - 0.05        # crossings of the wall along the shaft
            through = through[(through > -0.05) & (through < depth + 0.03)]
            if len(through) and depth < through.max() + MIN_INSIDE:
                continue
        elif lens[1] > skin.at(lens[None])[0] + lift - 0.015:
            continue
        on_way = hits(port, shaft, lv, lt)
        if len(on_way) and on_way[0] < depth:                              # the lens would be inside the liver
            continue
        forward = (target - lens) / np.linalg.norm(target - lens)
        k = draw_intrinsics(rng, ranges.intrinsics)
        axes = image_axes(forward, float(rng.uniform(-ranges.roll_deg, ranges.roll_deg)))
        camera = Camera(lens, axes, k["fov_deg"], k["width"], k["height"], target, False, k["principal"],
                        k["aspect"], k["field_radius"])
        return Placement(camera, port, name, float(np.degrees(beta)), lift, float(depth))
    raise ValueError("no port gives the scope a view of the liver; check the case's umbilicus and skin")
