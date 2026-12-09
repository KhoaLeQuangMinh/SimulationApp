"""A laparoscope looking at the liver from the front of the abdomen, and what it sees (pure numpy).

In laparoscopic liver surgery the camera goes in through the front abdominal wall (a port at the umbilicus, in the
epigastrium or under the right ribs) and sees the front and lower surfaces of the liver; the back and the top lie
against the diaphragm and are never seen. So the camera is placed by two angles measured from straight in front of
the abdomen (toward the patient's right, toward the feet), a distance from the liver and an aim point, all in the
patient frame (x toward the patient's right, y front, z head): a view always comes from the front, however the
table is tilted. The lens stays inside the abdomen: with the CO2 in, the front wall is lifted (`wall_lift`, assumed),
and the camera is moved closer to the liver when it would otherwise be in or beyond the wall (FrontSkin, room).

What it sees: the liver surface is rendered into a depth buffer at the camera's resolution (a pinhole camera, OpenCV
conventions: x right, y down, z forward); a point is seen if nothing is nearer on its line of sight. In the window and
by default, other organs and the abdominal wall do not hide the liver, as in PIVOTS's data pipeline
(nonrigid-data-generation-pipeline, SurfaceExtractionFromCameraBlock, which casts rays to every vertex instead: the same
result at this resolution); the batch generator passes occluders (domain/occluders.py). The camera can have any pinhole
intrinsics (fx, fy, principal point) and a round image field, as many laparoscopes show.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from simapp.domain.geometry import orient_outward, vertex_normals
from simapp.domain.params import Parameter, ParamKind

M = "camera"
IMAGES = {"16:9": (960, 540), "4:3": (960, 720)}    # PIVOTS's camera images (1920 x 1080, halved)
NEAR = 0.005                                         # m: surface closer than this to the lens is not drawn
TOLERANCE = 0.002                                    # m: a point this close behind the nearest surface still counts
WALL = 0.015                                         # m: skin, fat and muscle in front of the lens, at least
MIN_DISTANCE = 0.02                                  # m: never closer to the liver than this
CHUNK = 1_000_000                                    # pixel tests at a time (memory)

PARAMETERS = [
    Parameter(M, "from_right", "Angle toward the patient's right", 0.0, ParamKind.LIVE, unit="deg",
              minimum=-60.0, maximum=60.0,
              help="Where the camera is, seen from the liver: 0 is straight in front of the abdomen; positive "
                   "toward the patient's right side, negative toward the left"),
    Parameter(M, "from_feet", "Angle toward the feet", 50.0, ParamKind.LIVE, unit="deg", minimum=-30.0,
              maximum=80.0,
              help="0 is straight in front of the abdomen; positive toward the feet, looking up toward the head as "
                   "through a port at the umbilicus (about 50-70); negative toward the head"),
    Parameter(M, "distance", "Distance from the liver", 0.12, ParamKind.LIVE, unit="m", display_unit="mm",
              display_scale=1000.0, minimum=0.03, maximum=0.25,
              help="From the point it looks at on the liver to the lens; shortened if the lens would be in or beyond "
                   "the abdominal wall", source="PIVOTS's camera data: 50-200 mm"),
    Parameter(M, "aim_right", "Aim: toward the patient's right", 0.0, ParamKind.LIVE, unit="m", display_unit="mm",
              display_scale=1000.0, minimum=-0.12, maximum=0.12,
              help="Where it looks, from the liver's centre: positive toward the right lobe, negative toward the "
                   "left lobe"),
    Parameter(M, "aim_head", "Aim: toward the head", 0.0, ParamKind.LIVE, unit="m", display_unit="mm",
              display_scale=1000.0, minimum=-0.10, maximum=0.10),
    Parameter(M, "roll", "Image rotation", 0.0, ParamKind.LIVE, unit="deg", minimum=-180.0, maximum=180.0,
              help="Turns the image about the viewing direction; at 0 the patient's head is up in the image"),
    Parameter(M, "fov", "Field of view (across)", 70.0, ParamKind.LIVE, unit="deg", minimum=30.0, maximum=120.0,
              source="PIVOTS's camera: 70 degrees, a standard laparoscope (Shapira et al.)"),
    Parameter(M, "image", "Image shape", "16:9", ParamKind.LIVE, choices=tuple(IMAGES),
              source="PIVOTS's camera: 16:9 or 4:3, 960 pixels across"),
    Parameter(M, "wall_lift", "Abdominal wall lift (CO2)", 0.03, ParamKind.LIVE, unit="m", display_unit="mm",
              display_scale=1000.0, minimum=0.0, maximum=0.08,
              help="How far the CO2 lifts the front abdominal wall above where the CT shows it. The lens stays at "
                   "least 15 mm (skin, fat, muscle) behind the lifted skin",
              source="assumed: a few centimetres at 12-15 mmHg"),
]
DEFAULTS = {p.key: p.default for p in PARAMETERS}

# A random view for each training sample: still from the front, within these ranges (and inside the body: see
# room). The two angles cover the usual ports (umbilicus, epigastrium, right and left upper quadrant).
RANDOM_RANGES = {
    f"{M}.from_right": (-45.0, 45.0),
    f"{M}.from_feet": (0.0, 70.0),
    f"{M}.distance": (0.05, 0.20),
    f"{M}.aim_right": (-0.05, 0.05),
    f"{M}.aim_head": (-0.04, 0.04),
    f"{M}.roll": (-30.0, 30.0),
}


@dataclass(frozen=True)
class Camera:
    position: np.ndarray        # (3,) m
    axes: np.ndarray            # (3, 3) rows: the camera's right, down and forward directions
    fov_deg: float              # across the image
    width: int                  # pixels
    height: int
    target: np.ndarray          # (3,) the point it looks at
    limited: bool = False       # the abdominal wall made it closer than asked
    principal: tuple[float, float] | None = None    # pixel where the optical axis meets the image (default: centre)
    aspect: float = 1.0         # fy / fx (non-square pixels)
    field_radius: float | None = None               # px: a round image (the scope's field stop), about the principal
    #                                                 point; None: the whole rectangle is image

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.position - self.target))

    @property
    def focal_px(self) -> float:
        """fx: from the field of view across the image (measured through the image centre)."""
        return self.width / 2.0 / np.tan(np.radians(self.fov_deg) / 2.0)

    @property
    def fx(self) -> float:
        return self.focal_px

    @property
    def fy(self) -> float:
        return self.focal_px * self.aspect

    @property
    def cx(self) -> float:
        return self.width / 2.0 if self.principal is None else float(self.principal[0])

    @property
    def cy(self) -> float:
        return self.height / 2.0 if self.principal is None else float(self.principal[1])

    @property
    def vertical_fov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan(self.height / 2.0 / self.fy)))

    @property
    def intrinsics(self) -> np.ndarray:
        """3x3 pinhole matrix K (pixels)."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def centred(self) -> Camera:
        """Same camera with principal point at the image centre (W/2, H/2), as P2I-LReg back-projects clouds."""
        return replace(self, principal=None)

    @property
    def intrinsics_centred(self) -> np.ndarray:
        """3x3 pinhole matrix K_c with principal point at (W/2, H/2)."""
        return self.centred.intrinsics

    @property
    def world_to_camera(self) -> np.ndarray:
        """4x4: a point in this frame -> camera coordinates (x right, y down, z forward, m)."""
        m = np.eye(4)
        m[:3, :3] = self.axes
        m[:3, 3] = -self.axes @ self.position
        return m

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(points, float)) - self.position) @ self.axes.T

    def pixels(self, c: np.ndarray, z: np.ndarray) -> np.ndarray:
        """(n, 2) pixel coordinates of camera-frame points c at depths z (z must be positive)."""
        return np.stack([self.fx * c[:, 0] / z + self.cx, self.fy * c[:, 1] / z + self.cy], axis=1)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (n, 2) and depth (n,) of points in front of the camera (nan behind it)."""
        c = self.to_camera(points)
        z = c[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = self.pixels(c, z)
        uv[z <= 0] = np.nan
        return uv, z

    def in_field(self, uv: np.ndarray) -> np.ndarray:
        """(n,) True for pixel coordinates inside the image (the rectangle, and the round field if there is one)."""
        uv = np.atleast_2d(uv)
        with np.errstate(invalid="ignore"):
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
            if self.field_radius is not None:
                ok &= np.hypot(uv[:, 0] - self.cx, uv[:, 1] - self.cy) <= self.field_radius
        return ok

    def field_mask(self) -> np.ndarray:
        """(height, width) True for the pixels that are image (pixel centres in the field)."""
        y, x = np.mgrid[:self.height, :self.width]
        return self.in_field(np.stack([x.ravel() + 0.5, y.ravel() + 0.5], 1)).reshape(self.height, self.width)

    def rays(self) -> np.ndarray:
        """(height, width, 3) camera-frame direction of each pixel centre, scaled to depth 1 (z = 1)."""
        y, x = np.mgrid[:self.height, :self.width]
        return np.stack([(x + 0.5 - self.cx) / self.fx, (y + 0.5 - self.cy) / self.fy, np.ones(x.shape)], -1)

    def frustum(self, depth: float) -> np.ndarray:
        """(4, 3) corners of the image at this depth: top left, top right, bottom right, bottom left."""
        xs = depth * (np.array([0.0, self.width]) - self.cx) / self.fx
        ys = depth * (np.array([0.0, self.height]) - self.cy) / self.fy
        local = np.array([[xs[0], ys[0], depth], [xs[1], ys[0], depth], [xs[1], ys[1], depth],
                          [xs[0], ys[1], depth]])
        return self.position + local @ self.axes

    def resized(self, width: int) -> Camera:
        """The same view at another resolution (the preview renders at a lower one)."""
        k = width / self.width
        return replace(self, width=int(width), height=max(1, round(self.height * k)),
                       principal=None if self.principal is None else (self.principal[0] * k, self.principal[1] * k),
                       field_radius=None if self.field_radius is None else self.field_radius * k)

    def moved(self, offset: np.ndarray) -> Camera:
        return replace(self, position=self.position + offset, target=self.target + offset)


def direction(from_right_deg: float, from_feet_deg: float) -> np.ndarray:
    """Unit vector from the liver toward the camera, patient frame: (0, 1, 0) is straight in front."""
    a, e = np.radians(from_right_deg), np.radians(from_feet_deg)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)])


def angles_toward(point: np.ndarray, vertices: np.ndarray, values: Mapping) -> tuple[float, float]:
    """(from_right, from_feet) in degrees that put the camera on the line from the aim point to `point`, e.g. a
    port on the abdominal wall."""
    v = {**DEFAULTS, **{k: values[k] for k in values if k.startswith(f"{M}.")}}
    d = np.asarray(point, float) - _aim(np.asarray(vertices, float), v)
    d /= np.linalg.norm(d)
    return float(np.degrees(np.arctan2(d[0], d[1]))), float(np.degrees(np.arcsin(np.clip(-d[2], -1.0, 1.0))))


def _aim(vertices: np.ndarray, v: Mapping) -> np.ndarray:
    return vertices.mean(0) + np.array([v[f"{M}.aim_right"], 0.0, v[f"{M}.aim_head"]])


def laparoscope(vertices: np.ndarray, triangles: np.ndarray, values: Mapping, skin: FrontSkin | None = None
                ) -> Camera:
    """The camera for these settings (camera.* keys; missing ones take their defaults), looking at this liver
    surface: it aims at the liver's centre plus the aim offsets, looks at the first surface point in that direction
    and stands `distance` in front of it, or closer if the lifted abdominal wall (from the CT's skin) is nearer."""
    v = {**DEFAULTS, **{k: values[k] for k in values if k.startswith(f"{M}.")}}
    vertices = np.asarray(vertices, float)
    d = direction(v[f"{M}.from_right"], v[f"{M}.from_feet"])
    aim = _aim(vertices, v)
    span = float(np.linalg.norm(vertices.max(0) - vertices.min(0)))
    hit = first_hit(aim + d * 2.0 * span, -d, vertices, triangles)
    target = aim if hit is None else hit
    wanted = float(v[f"{M}.distance"])
    distance = wanted if skin is None else room(target, d, wanted, skin, float(v[f"{M}.wall_lift"]))
    forward = -d
    up = _perpendicular(np.array([0.0, 0.0, 1.0]), forward)         # the head up in the image
    if up is None:                                                   # looking along the body: the front up
        up = _perpendicular(np.array([0.0, 1.0, 0.0]), forward)
    up = _rotate(up, forward, -float(v[f"{M}.roll"]))
    down = -up
    axes = np.stack([np.cross(down, forward), down, forward])
    width, height = IMAGES[str(v[f"{M}.image"])]
    return Camera(target + d * distance, axes, float(v[f"{M}.fov"]), width, height, target, distance < wanted - 1e-9)


def random_view(rng: np.random.Generator, values: Mapping | None = None) -> dict:
    """Camera settings for one training sample: each in RANDOM_RANGES, the image shape 16:9 or 4:3."""
    out = {**DEFAULTS, **(values or {})}
    out.update({k: float(rng.uniform(lo, hi)) for k, (lo, hi) in RANDOM_RANGES.items()})
    out[f"{M}.image"] = str(rng.choice(tuple(IMAGES)))
    return out


def first_hit(origin: np.ndarray, ray: np.ndarray, vertices: np.ndarray, triangles: np.ndarray
              ) -> np.ndarray | None:
    """Where a ray first meets a triangle surface (Moller-Trumbore over all triangles), or None."""
    tri = np.asarray(triangles)
    a, b, c = (vertices[tri[:, i]] for i in range(3))
    e1, e2 = b - a, c - a
    p = np.cross(ray, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-18
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    s = origin - a
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    w = (q @ ray) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0)
    return origin + ray * float(t[hit].min()) if hit.any() else None


def render(camera: Camera, vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest triangle (-1: none) and its depth (m; inf: none) at each pixel, both (height, width).

    A z-buffer in numpy: each triangle is tested at the pixel centres inside its bounding box, depth is
    interpolated perspective-correctly (1/z is linear on the image)."""
    ids, depth, _ = _render(camera, vertices, triangles, want_bary=False)
    return ids, depth


def render_with_bary(camera: Camera, vertices: np.ndarray, triangles: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Like `render`, also returning perspective-correct 3D barycentric weights (height, width, 3) for each hit pixel."""
    return _render(camera, vertices, triangles, want_bary=True)


def _render(camera: Camera, vertices: np.ndarray, triangles: np.ndarray, want_bary: bool
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    w, h = camera.width, camera.height
    tri = np.asarray(triangles)
    c = camera.to_camera(vertices)
    z = c[:, 2]
    uv = camera.pixels(c, np.maximum(z, NEAR))                                       # behind: unused
    tu, tv, tz = uv[tri, 0], uv[tri, 1], z[tri]
    front = (tz > NEAR).all(1)
    x0, x1 = np.ceil(tu.min(1) - 0.5), np.floor(tu.max(1) - 0.5)
    y0, y1 = np.ceil(tv.min(1) - 0.5), np.floor(tv.max(1) - 0.5)
    keep = front & (x1 >= 0) & (x0 <= w - 1) & (y1 >= 0) & (y0 <= h - 1)
    sel = np.flatnonzero(keep)
    x0, x1 = np.clip(x0[sel], 0, w - 1).astype(np.int64), np.clip(x1[sel], 0, w - 1).astype(np.int64)
    y0, y1 = np.clip(y0[sel], 0, h - 1).astype(np.int64), np.clip(y1[sel], 0, h - 1).astype(np.int64)
    (u0, u1, u2), (v0, v1, v2), (z0, z1, z2) = tu[sel].T, tv[sel].T, tz[sel].T
    den = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
    good = (np.abs(den) > 1e-12) & (x1 >= x0) & (y1 >= y0)
    den = np.where(good, den, 1.0)
    # Barycentric weights and 1/z as affine functions of the pixel centre (cx, cy), one set per triangle
    a0, b0 = (v1 - v2) / den, (u2 - u1) / den
    a1, b1 = (v2 - v0) / den, (u0 - u2) / den
    c0, c1 = -(a0 * u2 + b0 * v2), -(a1 * u2 + b1 * v2)
    iz0, iz1, iz2 = 1.0 / z0, 1.0 / z1, 1.0 / z2
    az, bz = a0 * (iz0 - iz2) + a1 * (iz1 - iz2), b0 * (iz0 - iz2) + b1 * (iz1 - iz2)
    cz = c0 * (iz0 - iz2) + c1 * (iz1 - iz2) + iz2
    nx = x1 - x0 + 1
    counts = np.where(good, nx * (y1 - y0 + 1), 0)
    depth = np.full(w * h, np.inf)
    ids = np.full(w * h, -1, np.int64)
    bary = np.zeros((w * h, 3), np.float32) if want_bary else None
    ends = np.cumsum(counts)
    start = 0
    while start < len(sel):                                   # triangles in groups of about CHUNK pixel tests
        stop = max(int(np.searchsorted(ends, (ends[start - 1] if start else 0) + CHUNK, "right")), start + 1)
        group = np.arange(start, stop)
        start = stop
        n = counts[group]
        if not n.sum():
            continue
        t = np.repeat(group, n)
        local = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        px, py = x0[t] + local % nx[t], y0[t] + local // nx[t]
        cx, cy = px + 0.5, py + 0.5
        l0, l1 = a0[t] * cx + b0[t] * cy + c0[t], a1[t] * cx + b1[t] * cy + c1[t]
        inside = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1)
        inv_z = az[t] * cx + bz[t] * cy + cz[t]
        inside &= inv_z > 0
        ti = t[inside]
        pix, dep, which = (py * w + px)[inside], 1.0 / inv_z[inside], sel[ti]
        np.minimum.at(depth, pix, dep)
        win = dep <= depth[pix]
        ids[pix[win]] = which[win]
        if want_bary:
            tw = ti[win]
            w0 = (l0[inside][win] * iz0[tw]) / inv_z[inside][win]
            w1 = (l1[inside][win] * iz1[tw]) / inv_z[inside][win]
            w2 = 1.0 - w0 - w1
            bary[pix[win], 0] = w0
            bary[pix[win], 1] = w1
            bary[pix[win], 2] = w2
    return ids.reshape(h, w), depth.reshape(h, w), (None if bary is None else bary.reshape(h, w, 3))


def seen_vertices(camera: Camera, vertices: np.ndarray, triangles: np.ndarray, tolerance: float = TOLERANCE,
                  occluders: tuple[np.ndarray, np.ndarray] | None = None, depth: np.ndarray | None = None
                  ) -> np.ndarray:
    """(n,) True for the vertices the camera sees: inside the image (and its round field), facing the camera (by the
    vertex normal), with nothing nearer than `tolerance` in front of them (the deepest of the four pixel centres
    around the vertex on the image, so that a surface seen almost edge-on does not hide itself). Like PIVOTS's ray to
    every vertex, it keeps the surface right up to the outline, where triangles are too thin on the image to cover a
    pixel of their own. The surface must be closed (its triangles are oriented outward here). `occluders`: other
    surfaces (vertices, triangles) that can hide it: organs, ligaments, the abdominal wall. `depth`: the depth buffer
    of exactly this camera, surface and occluders, if it was rendered already."""
    vertices = np.asarray(vertices, float)
    triangles = orient_outward(vertices, np.asarray(triangles))
    if depth is None:
        _, depth = render(camera, *with_occluders(vertices, triangles, occluders))
    uv, z = camera.project(vertices)
    w, h = camera.width, camera.height
    facing = ((camera.position - vertices) * vertex_normals(vertices, triangles)).sum(1) > 0
    inside = facing & (z > NEAR) & camera.in_field(uv)
    seen = np.zeros(len(vertices), bool)
    i = np.flatnonzero(inside)
    x0, y0 = np.floor(uv[i, 0] - 0.5).astype(int), np.floor(uv[i, 1] - 0.5).astype(int)
    deepest = np.full(len(i), -np.inf)
    for dx in (0, 1):
        for dy in (0, 1):
            deepest = np.maximum(deepest, depth[np.clip(y0 + dy, 0, h - 1), np.clip(x0 + dx, 0, w - 1)])
    seen[i] = deepest >= z[i] - tolerance
    return seen


def with_occluders(vertices: np.ndarray, triangles: np.ndarray, occluders: tuple[np.ndarray, np.ndarray] | None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """One mesh of a surface and its occluders; the surface's triangles come first (render's ids below
    len(triangles) are the surface)."""
    if occluders is None or not len(occluders[1]):
        return vertices, triangles
    ov, ot = occluders
    return np.concatenate([vertices, ov]), np.concatenate([triangles, np.asarray(ot) + len(vertices)])


def seen_triangles(camera: Camera, vertices: np.ndarray, triangles: np.ndarray,
                   occluders: tuple[np.ndarray, np.ndarray] | None = None, depth: np.ndarray | None = None
                   ) -> np.ndarray:
    """(m,) True for the triangles the camera sees: all three corners seen (as PIVOTS's pipeline keeps them)."""
    return seen_vertices(camera, vertices, triangles, occluders=occluders, depth=depth)[np.asarray(triangles)].all(1)


@dataclass(frozen=True)
class FrontSkin:
    """Where the front of the body is: the height (patient y) of the CT's front skin above each point of a 5 mm grid
    over the patient's left-right (x) and head-feet (z) directions."""

    origin: np.ndarray          # (2,) x, z of the first cell's centre
    cell: float                 # m
    height: np.ndarray          # (nx, nz) m; nan where there is no body

    @classmethod
    def of(cls, skin_vertices: np.ndarray, cell: float = 0.005) -> FrontSkin:
        s = np.asarray(skin_vertices, float)
        lo = s[:, [0, 2]].min(0)
        ij = np.floor((s[:, [0, 2]] - lo) / cell).astype(int)
        height = np.full(ij.max(0) + 1, -np.inf)
        np.maximum.at(height, (ij[:, 0], ij[:, 1]), s[:, 1])
        filled = height.copy()                       # close one-cell gaps between the skin's vertices
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                filled = np.maximum(filled, np.roll(np.roll(height, di, 0), dj, 1))
        filled[~np.isfinite(filled)] = np.nan
        return cls(lo + cell / 2.0, cell, filled)

    def at(self, points: np.ndarray) -> np.ndarray:
        """(n,) front skin height above each point (nan beyond the body's sides, head or feet)."""
        p = np.atleast_2d(np.asarray(points, float))
        ij = np.round((p[:, [0, 2]] - self.origin) / self.cell).astype(int)
        ok = (ij >= 0).all(1) & (ij < self.height.shape).all(1)
        out = np.full(len(p), np.nan)
        out[ok] = self.height[ij[ok, 0], ij[ok, 1]]
        return out

    def depth(self, point: np.ndarray) -> float | None:
        """How far a point lies behind the front skin of the CT (m; negative: in front of it); None beyond the body."""
        h = self.at(point)[0]
        return None if np.isnan(h) else float(h - np.asarray(point)[1])


def room(target: np.ndarray, d: np.ndarray, wanted: float, skin: FrontSkin, lift: float) -> float:
    """How far from `target` along `d` the lens can go (up to `wanted`) and stay inside the abdomen: at least WALL
    behind the skin lifted by `lift`. Never less than MIN_DISTANCE."""
    s = np.arange(0.0, wanted + 1e-9, 0.002)
    p = target + s[:, None] * d
    with np.errstate(invalid="ignore"):
        inside = p[:, 1] <= skin.at(p) + lift - WALL                  # nan (beyond the body) counts as outside
    out = np.flatnonzero(~inside)
    reach = wanted if not len(out) else (s[out[0] - 1] if out[0] > 0 else 0.0)
    return float(max(reach, min(MIN_DISTANCE, wanted)))


def _perpendicular(v: np.ndarray, d: np.ndarray) -> np.ndarray | None:
    p = v - d * (v @ d)
    n = np.linalg.norm(p)
    return p / n if n > 0.2 else None


def _rotate(v: np.ndarray, axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """v turned about a unit axis by angle_deg (right-handed; Rodrigues)."""
    t = np.radians(angle_deg)
    return v * np.cos(t) + np.cross(axis, v) * np.sin(t) + axis * (axis @ v) * (1.0 - np.cos(t))
