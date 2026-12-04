"""Partial intraoperative surfaces the way PIVOTS's data pipeline makes them (nonrigid-data-generation-pipeline:
SurfaceExtractionBlock and AddSurfaceNoiseBlock), in numpy: a random patch of the surface, and the noise added to a
partial surface. The camera's view is in camera.py.

Same algorithms, random distributions and defaults as the pipeline, so a network sees the same kind of input as
PIVOTS was trained on. One difference: the pipeline first subdivides its surfaces 5-15 times (its meshes are coarse)
so that the noise is fine-grained; ours is already at the CT's resolution (about 1.5 mm, as fine as theirs after
subdividing), so it is not subdivided.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simapp.domain.geometry import face_area_normals, vertex_normals
from simapp.domain.metrics import closest_points_on_triangles

# -- Perlin noise, as VTK's vtkPerlinNoise computes it (Greg Ward's version, Graphics Gems II; same values) -------


def _frand(seed: np.ndarray) -> np.ndarray:
    s = seed.astype(np.uint32)
    s = (s << np.uint32(13)) ^ s
    r = (s * (s * s * np.uint32(15731) + np.uint32(789221)) + np.uint32(1376312589)) & np.uint32(0x7FFFFFFF)
    return 1.0 - r.astype(np.float64) / 1073741824.0


def _corner(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> list[np.ndarray]:
    def seed(a: int, b: int, c: int) -> np.ndarray:
        return (a * ix + b * iy + c * iz) & 0xFFFFFFFF
    return [_frand(seed(67, 59, 71)), _frand(seed(73, 79, 83)), _frand(seed(89, 97, 101)),
            _frand(seed(103, 107, 109))]


def _hermite(p0, p1, r0, r1, t):
    return (p0 * ((2 * t - 3) * t * t + 1) + p1 * (-2 * t + 3) * t * t + r0 * ((t - 2) * t + 1) * t
            + r1 * (t - 1) * t * t)


def perlin(points: np.ndarray, frequency, phase, amplitude: float = 1.0) -> np.ndarray:
    """(n,) vtkPerlinNoise(frequency, phase, amplitude) at each point: smooth noise, mostly within +-amplitude."""
    x = np.asarray(points, float) * np.asarray(frequency, float) - 2.0 * np.asarray(phase, float)
    lo = np.floor(x).astype(np.int64)
    t = x - lo

    def interpolate(i: int, n: int) -> list[np.ndarray]:
        if n == 0:
            return _corner(lo[:, 0] + (i & 1), lo[:, 1] + ((i >> 1) & 1), lo[:, 2] + (i >> 2))
        n -= 1
        f0, f1 = interpolate(i, n), interpolate(i | (1 << n), n)
        tn = t[:, n]
        return [(1 - tn) * f0[k] + tn * f1[k] for k in range(3)] + [_hermite(f0[3], f1[3], f0[n], f1[n], tn)]
    return amplitude * interpolate(0, 3)[3]


# -- surfaces ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Surface:
    vertices: np.ndarray     # (n, 3)
    triangles: np.ndarray    # (m, 3)

    @property
    def area(self) -> float:
        return float(np.linalg.norm(face_area_normals(self.vertices, self.triangles), axis=1).sum())


def submesh(vertices: np.ndarray, triangles: np.ndarray, keep: np.ndarray) -> Surface:
    """The kept triangles, with only the vertices they use (renumbered, in their original order)."""
    tri = np.asarray(triangles)[keep]
    used = np.unique(tri)
    index = np.full(len(vertices), -1)
    index[used] = np.arange(len(used))
    return Surface(np.asarray(vertices)[used], index[tri])


def _uniform(rng: np.random.Generator, lo_hi) -> float:
    return float(rng.uniform(*lo_hi))


# -- random patch (SurfaceExtractionBlock) ------------------------------------------------------------------------

@dataclass(frozen=True)
class PatchRanges:
    amount: tuple[float, float] = (0.1, 1.0)          # share of the surface's points to keep
    w_distance: tuple[float, float] = (0.1, 1.0)
    w_normal: tuple[float, float] = (0.1, 1.0)
    w_noise: tuple[float, float] = (0.1, 1.0)


def random_patch(vertices: np.ndarray, triangles: np.ndarray, rng: np.random.Generator,
                 ranges: PatchRanges = PatchRanges()) -> tuple[np.ndarray, dict]:
    """(m,) mask of the triangles in a random patch, and its settings: PIVOTS's random_surface. Around a random
    centre point, each point gets a likelihood of being dropped: w_distance x distance (m) + w_normal x angle between
    the normals (rad) + w_noise x |Perlin noise|; the points with the lowest likelihoods are kept, up to the drawn
    amount, and the triangles whose three corners are all kept form the patch."""
    amount = _uniform(rng, ranges.amount)
    w_distance, w_noise, w_normal = (_uniform(rng, r) for r in (ranges.w_distance, ranges.w_noise, ranges.w_normal))
    settings = {"partial_surface_amount": amount, "partial_surface_w_distance": w_distance,
                "partial_surface_w_noise": w_noise, "partial_surface_w_normal": w_normal}
    tri = np.asarray(triangles)
    if amount >= 1.0:
        return np.ones(len(tri), bool), settings
    v = np.asarray(vertices, float)
    normals = vertex_normals(v, tri)
    centre = int(rng.integers(0, len(v)))
    phase = rng.random(3) * 150.0
    angle = np.arccos(np.clip(normals @ normals[centre], -1.0, 1.0))
    likelihood = (w_distance * np.linalg.norm(v - v[centre], axis=1) + w_normal * angle
                  + w_noise * np.abs(perlin(v, (15.0, 15.0, 15.0), phase)))
    top = float(likelihood.max())
    wanted = int(amount * len(v)) + 1
    bins = np.bincount((likelihood / top * 249).astype(int), minlength=250)      # the pipeline's 250-bin histogram
    first = np.flatnonzero(np.cumsum(bins) >= wanted)
    threshold = (first[0] + 1) / 250 * top if len(first) else top
    kept = likelihood <= threshold
    return kept[tri].all(1), settings


# -- noise (AddSurfaceNoiseBlock) ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class NoiseRanges:
    perlin_amplitude: tuple[float, float] = (0.0, 0.01)      # m: smooth, low-frequency displacement
    perlin_frequency: tuple[float, float] = (10.0, 70.0)     # per m
    sigma: tuple[float, float] = (0.0, 0.003)                # m: Gaussian, per point and axis
    sparsify_frequency: tuple[float, float] = (1.0, 5.0)     # per m: size of the holes (low: few large ones)
    holes: bool = True


def add_noise(surface: Surface, rng: np.random.Generator, ranges: NoiseRanges = NoiseRanges()
              ) -> tuple[Surface, dict]:
    """A noisy copy of a partial surface, and the noise drawn: Perlin displacement, Gaussian displacement, then
    holes (points dropped where another Perlin noise is high; a triangle goes if any of its corners goes)."""
    amplitude = _uniform(rng, ranges.perlin_amplitude)
    fx, fy, _fz = (_uniform(rng, ranges.perlin_frequency) for _ in range(3))
    sigma = _uniform(rng, ranges.sigma)
    sparsify = _uniform(rng, ranges.sparsify_frequency)
    v = np.array(surface.vertices, float)
    # The pipeline passes frequency_x for z as well (add_perlin_noise_to_surface call); kept for the same noise
    d = [perlin(v, (f, f, f), rng.integers(1, 1000, 3), amplitude) for f in (fx, fy, fx)]
    v = v + np.stack(d, axis=1)
    v = v + rng.normal(0.0, sigma, v.shape) if sigma > 0 else v
    keep = np.ones(len(surface.triangles), bool)
    if ranges.holes:
        chance = (perlin(v, (sparsify,) * 3, rng.random(3) * 150.0) + 1.0) / 2.0 - 0.3
        dropped = rng.uniform(0.0, 1.0, len(v)) < chance
        keep = ~dropped[surface.triangles].any(1)
    noisy = submesh(v, surface.triangles, keep)
    params = {"perlin_noise_amplitude": amplitude, "gaussian_noise_sigma": sigma, "subdivide_factor": 1.0,
              "sparsify_frequency": sparsify if ranges.holes else 0.0, "perlin_frequencies": [fx, fy, fx]}
    return noisy, params


def covered_fraction(full_area: float, clean: Surface, noisy: Surface) -> float:
    """Share of the whole liver surface the noisy surface still covers: the pipeline's estimate (the clean partial
    surface's triangles nearest to a noisy point, by area, over the whole surface's area). The pipeline's noisy
    surfaces have 5-15 times more points than the clean one's triangles (it subdivides them); ours are not
    subdivided, so each noisy triangle is sampled at seven points (corners, centre, and halfway from the centre to
    each corner) to cover the clean triangles as densely."""
    if not len(noisy.triangles) or not len(clean.triangles):
        return 0.0
    from scipy.spatial import cKDTree
    a, b, c = (noisy.vertices[noisy.triangles[:, i]] for i in range(3))
    centre = (a + b + c) / 3.0
    points = np.concatenate([noisy.vertices, centre, (a + centre) / 2, (b + centre) / 2, (c + centre) / 2])
    tri = clean.triangles
    corners = [clean.vertices[tri[:, i]] for i in range(3)]
    k = min(4, len(tri))                          # the nearest triangle is among those with the 4 nearest centres
    _, near = cKDTree(sum(corners) / 3.0).query(points, k)
    near = np.asarray(near).reshape(len(points), -1)
    best = np.full(len(points), np.inf)
    nearest = near[:, 0].copy()
    for j in range(near.shape[1]):
        t = near[:, j]
        d = np.linalg.norm(points - closest_points_on_triangles(points, *(x[t] for x in corners)), axis=1)
        better = d < best
        best[better], nearest[better] = d[better], t[better]
    hit = np.unique(nearest)
    area = np.linalg.norm(face_area_normals(clean.vertices, clean.triangles[hit]), axis=1).sum()
    return float(area / full_area)
