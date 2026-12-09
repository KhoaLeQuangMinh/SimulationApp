"""The liver as a real pipeline sees it: a depth map from the laparoscope, the liver's pixels turned back into 3D
points (pure numpy).

Real intraoperative point clouds (P2I-LReg, LLR-LUS) come from a depth map and a liver mask: one point per pixel of
the mask, dense near the camera and sparse far away, with the errors of the depth pipeline. Here the depth map is
rendered exactly (liver and occluders, domain/camera.py: render) and the errors of one of two kinds of pipeline are
added per view, each drawn within a range:

monocular (default; Depth Anything and similar networks): a depth for every pixel, so the cloud is the mask filled,
with no holes; it splits only where the mask does (an organ or ligament across the liver).
- no true scale: every depth times a factor (the cloud grows or shrinks about the lens, so it also moves), and an
  offset in inverse depth (relative depth networks predict inverse depth up to scale and offset), which bends the
  shape with distance; the true values are recorded, so a model can learn to find the scale from the CT's size;
- depth blurred across edges: the liver's sharp edges come out rounded, the outline is pulled toward its
  neighbours, and where the liver hides part of itself the two depths are joined by a slope instead of a gap;
- a smooth error across the image (broad patches of wrong shape), little per-pixel noise.
stereo (stereo matching, depth sensors): noise growing with the square of the depth, the outline lost, holes where
the wet surface mirrors the light (coaxial light: where the surface faces the lens), blotches of missing depth.

Both: the liver mask a few pixels too large or too small (segmentation error: a larger mask takes in the edge of
whatever is next to the liver), small holes in the mask filled and small pieces dropped (as a segmentation is cleaned);
every piece of the mask is kept (`pieces: all`), or only the largest.

The points are triangulated on the pixel grid, so the result is a surface like PIVOTS's partial surfaces, at most
`max_points` points (every k-th pixel). The stereo kind leaves no triangle across a depth jump; the monocular kind has
no jumps to leave.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from simapp.domain.camera import Camera, render_with_bary, with_occluders
from simapp.domain.geometry import face_area_normals, orient_outward
from simapp.domain.partial import Surface, perlin, submesh


@dataclass(frozen=True)
class DepthNoiseRanges:
    profile: str = "monocular"                              # "monocular" (Depth Anything-like) or "stereo"
    scale_mode: str = "pca"                                 # "pca" (P2I-LReg rule) or "random"
    backproject_centred: bool = True                        # back-project noisy cloud with image centre (K_c)
    sigma_floor: tuple[float, float] = (0.0, 0.0002)        # m, per pixel, at any depth
    sigma_100mm: tuple[float, float] = (0.0, 0.0003)        # m at 100 mm, growing with depth squared
    warp_100mm: tuple[float, float] = (0.0, 0.006)          # m at 100 mm (relative to depth): smooth error
    warp_frequency: tuple[float, float] = (1.0, 4.0)        # bumps across the image width
    scale: tuple[float, float] = (0.8, 1.25)                # random scale range (used when scale_mode == "random")
    inverse_shift: tuple[float, float] = (-0.3, 0.3)        # 1/m added to the inverse depth
    edge_blur_px: tuple[float, float] = (1.0, 4.0)          # monocular: depth blurred across edges (Gaussian sd)
    mask_px: tuple[int, int] = (-3, 3)                      # liver mask eroded (-) or dilated (+) by up to this
    hole_fill: float = 0.005                                # mask holes smaller than this share are filled
    min_piece: float = 0.02                                 # mask pieces smaller than this share are dropped
    pieces: str = "all"                                     # keep "all" pieces of the mask, or the "largest"
    edge_px: tuple[int, int] = (0, 3)                       # stereo: outline band dropped
    specular_deg: tuple[float, float] = (0.0, 8.0)         # stereo: holes where the surface faces the light
    blotches: tuple[float, float] = (0.0, 0.25)             # stereo: share of the liver lost in blotches
    max_points: int = 20000
    max_jump: float = 0.004                                 # m (or 4 % of the depth): stereo, the clean cloud


STEREO = DepthNoiseRanges(profile="stereo", scale_mode="random", backproject_centred=False,
                          sigma_floor=(0.0, 0.0005), sigma_100mm=(0.0, 0.0015),
                          warp_100mm=(0.0, 0.004), warp_frequency=(1.5, 5.0), scale=(1.0, 1.0),
                          inverse_shift=(0.0, 0.0), edge_blur_px=(0.0, 0.0))


@dataclass
class DepthView:
    """What the camera renders: depth (m, inf: nothing), which part is nearest (0 nothing, -1 liver, else the
    occluder's part id), the nearest surface's normal, the image field, and liver triangle + barycentric weights."""

    depth: np.ndarray           # (h, w)
    part: np.ndarray            # (h, w) int
    normal: np.ndarray          # (h, w, 3) unit, world frame
    field: np.ndarray           # (h, w) bool
    tri_id: np.ndarray | None = None    # (h, w) int32, liver triangle index or -1
    bary: np.ndarray | None = None      # (h, w, 3) float32, perspective-correct barycentric weights on liver

    @property
    def liver(self) -> np.ndarray:
        return (self.part == -1) & self.field


def pca_range(points: np.ndarray) -> float:
    """Range (max - min) of 3D points projected onto their first principal axis (m)."""
    pts = np.asarray(points, float)
    if len(pts) < 2:
        return 0.0
    centered = pts - pts.mean(0)
    _, eigvecs = np.linalg.eigh(centered.T @ centered)
    proj = centered @ eigvecs[:, -1]
    return float(proj.max() - proj.min())


def pca_scale_for_depth(camera: Camera, depth: np.ndarray, mask: np.ndarray, ct_range: float,
                        use_centred_k: bool = True) -> float:
    """P2I-LReg PCA scale factor: match the 1st-PC range of the full masked depth map (liver pixels back-projected
    in camera frame + all non-liver pixels at the lens (0, 0, 0)) to the CT liver's 1st-PC range."""
    cam = camera.centred if use_centred_k else camera
    valid = mask & np.isfinite(depth) & (depth > 0)
    if not valid.any() or ct_range <= 0:
        return 1.0
    rays = cam.rays()[valid]
    liver_pts = rays * depth[valid, None]
    n_total = int(depth.size)
    n_bg = n_total - len(liver_pts)
    mu = liver_pts.sum(0) / float(n_total)
    diff = liver_pts - mu
    cov = diff.T @ diff
    if n_bg > 0:
        cov = cov + float(n_bg) * np.outer(mu, mu)
    _, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, -1]
    proj = liver_pts @ axis
    lo, hi = float(proj.min()), float(proj.max())
    if n_bg > 0:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    r_cloud = hi - lo
    return float(ct_range / r_cloud) if r_cloud > 1e-12 else 1.0


def view(camera: Camera, liver: tuple[np.ndarray, np.ndarray],
         occluders: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> DepthView:
    """Render the liver (and occluders: vertices, triangles, part ids) into the camera's image."""
    lv, lt = np.asarray(liver[0], float), np.asarray(liver[1])
    lt_out = orient_outward(lv, lt)
    v, t = with_occluders(lv, lt, None if occluders is None else occluders[:2])
    ids, depth, bary = render_with_bary(camera, v, t)
    part = np.zeros(ids.shape, int)
    hit = ids >= 0
    is_liver = hit & (ids < len(lt))
    part[is_liver] = -1
    if occluders is not None and len(occluders[2]):
        occ = hit & ~is_liver
        part[occ] = np.asarray(occluders[2])[ids[occ] - len(lt)]
    v_out, t_out = with_occluders(lv, lt_out, None if occluders is None else occluders[:2])
    fn = face_area_normals(v_out, t_out)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    normal = np.zeros(ids.shape + (3,))
    normal[hit] = fn[ids[hit]]
    field = camera.field_mask()
    liver_hit = is_liver & field
    tri_id = np.where(liver_hit, ids, -1).astype(np.int32)
    bary_liver = np.where(liver_hit[..., None], bary, 0.0).astype(np.float32)
    return DepthView(depth, part, normal, field, tri_id, bary_liver)


def _shift_mask(mask: np.ndarray, px: int) -> np.ndarray:
    from scipy import ndimage
    if px > 0:
        return ndimage.binary_dilation(mask, iterations=px)
    if px < 0:
        return ndimage.binary_erosion(mask, iterations=-px)
    return mask


def _image_perlin(h: int, w: int, frequency: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth noise over the image, about -1..1, `frequency` bumps across its width."""
    y, x = np.mgrid[:h, :w] / float(w)
    pts = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    return perlin(pts, (frequency,) * 3, rng.random(3) * 150.0).reshape(h, w)


def _grid_surface(camera: Camera, depth: np.ndarray, keep: np.ndarray, stride: int, max_jump: float) -> Surface:
    """Pixels (every `stride`-th) back-projected at their depth, triangulated where neighbours do not jump
    (max_jump inf: all neighbours joined)."""
    rays = camera.rays()[::stride, ::stride]
    z = depth[::stride, ::stride]
    ok = keep[::stride, ::stride] & np.isfinite(z) & (z > 0)
    pts = (rays * np.where(ok, z, 0.0)[..., None]) @ camera.axes + camera.position      # camera -> world
    h, w = z.shape
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    zz = np.where(ok, z, np.nan)
    quad = np.stack([zz[:-1, :-1], zz[:-1, 1:], zz[1:, :-1], zz[1:, 1:]], -1)
    good = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    if np.isfinite(max_jump):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN quads: not triangulated
            span = np.nanmax(quad, -1) - np.nanmin(quad, -1)
            good &= span < np.maximum(max_jump, 0.04 * np.nanmin(quad, -1))
    tri = np.concatenate([np.stack([a[good], c[good], b[good]], 1), np.stack([b[good], c[good], d[good]], 1)])
    if not len(tri):
        return Surface(np.zeros((0, 3)), np.zeros((0, 3), int))
    return submesh(pts.reshape(-1, 3), tri, np.ones(len(tri), bool))


def stride_for(n_pixels: int, max_points: int) -> int:
    return max(1, int(np.ceil(np.sqrt(n_pixels / max(max_points, 1)))))


def clean_cloud(camera: Camera, dv: DepthView, ranges: DepthNoiseRanges = DepthNoiseRanges()) -> Surface:
    """The liver's visible pixels at their exact depth."""
    mask = dv.liver
    return _grid_surface(camera, dv.depth, mask, stride_for(int(mask.sum()), ranges.max_points), ranges.max_jump)


def _clean_mask(mask: np.ndarray, hole_fill: float, min_piece: float, pieces: str) -> np.ndarray:
    """Fill small holes, drop small pieces, keep all pieces or the largest (8-connected)."""
    from scipy import ndimage
    total = int(mask.sum())
    if not total:
        return mask
    holes, n = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    if n:
        size = np.bincount(holes.ravel())
        small = np.flatnonzero(size < hole_fill * total)
        mask = mask | np.isin(holes, small[small > 0])
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n:
        size = np.bincount(lab.ravel())
        size[0] = 0
        keep = np.flatnonzero((size > 0) & (size >= min_piece * total))
        if pieces == "largest" or not len(keep):
            keep = [int(size.argmax())]
        mask = np.isin(lab, keep)
    return mask


def _filled_depth(depth: np.ndarray) -> np.ndarray:
    """Depth with the empty pixels (inf) given their nearest pixel's depth, so it can be blurred."""
    from scipy import ndimage
    empty = ~np.isfinite(depth)
    if not empty.any() or empty.all():
        return depth
    _, (iy, ix) = ndimage.distance_transform_edt(empty, return_indices=True)
    return depth[iy, ix]


def noisy_cloud(camera: Camera, dv: DepthView, rng: np.random.Generator,
                ranges: DepthNoiseRanges = DepthNoiseRanges(),
                ct_range: float | None = None,
                return_depth: bool = False):
    """The liver as a depth pipeline would give it: the surface, its mask on the image, the errors drawn (and
    optionally the final noisy depth map when `return_depth=True`)."""
    from scipy import ndimage
    if ranges.profile not in ("monocular", "stereo"):
        raise ValueError(f"depth profile must be 'monocular' or 'stereo', not {ranges.profile!r}")
    if ranges.scale_mode not in ("pca", "random"):
        raise ValueError(f"scale_mode must be 'pca' or 'random', not {ranges.scale_mode!r}")
    mono = ranges.profile == "monocular"
    use_pca = ranges.scale_mode == "pca" and ct_range is not None
    h, w = dv.depth.shape
    lo, hi = ranges.scale
    rand_scale = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    p = {"profile": ranges.profile,
         "scale_mode": "pca" if use_pca else "random",
         "backproject_centred": bool(ranges.backproject_centred),
         "scale": 1.0 if use_pca else rand_scale,
         "inverse_shift_per_m": float(rng.uniform(*ranges.inverse_shift)),
         "sigma_floor_m": float(rng.uniform(*ranges.sigma_floor)),
         "sigma_100mm_m": float(rng.uniform(*ranges.sigma_100mm)),
         "warp_100mm_m": float(rng.uniform(*ranges.warp_100mm)),
         "warp_frequency": float(rng.uniform(*ranges.warp_frequency)),
         "mask_px": int(rng.integers(ranges.mask_px[0], ranges.mask_px[1] + 1))}
    if mono:
        p["edge_blur_px"] = float(rng.uniform(*ranges.edge_blur_px))
    else:
        p.update({"edge_px": int(rng.integers(ranges.edge_px[0], ranges.edge_px[1] + 1)),
                  "specular_deg": float(rng.uniform(*ranges.specular_deg)),
                  "blotches": float(rng.uniform(*ranges.blotches))})

    # the mask: segmentation error; a monocular network gives depth everywhere, stereo only where it matched
    mask = _shift_mask(dv.liver, p["mask_px"]) & dv.field
    glare = np.zeros_like(mask)
    if mono:
        z = _filled_depth(dv.depth)
        if p["edge_blur_px"] > 0:
            z = ndimage.gaussian_filter(z, p["edge_blur_px"])
    else:
        z = dv.depth.copy()
        mask &= np.isfinite(z)
        if p["edge_px"] > 0:
            mask &= ndimage.binary_erosion(mask, iterations=p["edge_px"])
        rays = camera.rays() @ camera.axes                    # world directions of each pixel
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        facing = np.degrees(np.arccos(np.clip(-(rays * dv.normal).sum(-1), -1.0, 1.0)))
        patch = 0.5 + 0.5 * _image_perlin(h, w, 25.0, rng)
        glare = facing < p["specular_deg"] * (0.4 + 1.2 * patch)
        if glare.any():
            glare = ndimage.binary_dilation(glare, iterations=1)
        mask &= ~glare
        if p["blotches"] > 0 and mask.any():
            field = _image_perlin(h, w, float(rng.uniform(3.0, 8.0)), rng)
            mask &= field < np.quantile(field[mask], 1.0 - p["blotches"])
    mask = _clean_mask(mask, ranges.hole_fill, ranges.min_piece, ranges.pieces)

    # depth errors: inverse-depth offset, smooth warp, per-pixel noise (act before PCA scaling)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if not use_pca:
            z = z * p["scale"]
        if p["inverse_shift_per_m"]:
            z = 1.0 / (1.0 / z + p["inverse_shift_per_m"])
        rel = np.where(np.isfinite(z) & (z > 0), z / 0.1, 0.0)
        warp = _image_perlin(h, w, p["warp_frequency"], rng) * p["warp_100mm_m"] * rel
        sigma = p["sigma_floor_m"] + p["sigma_100mm_m"] * rel ** 2
        z = z + warp + rng.normal(0.0, 1.0, z.shape) * sigma
    if use_pca:
        sigma_pca = pca_scale_for_depth(camera, z, mask, ct_range, use_centred_k=ranges.backproject_centred)
        z = z * sigma_pca
        p["sigma_pca"] = float(sigma_pca)
        p["scale"] = float(sigma_pca)
    else:
        p["sigma_pca"] = float("nan")
    valid = mask & dv.liver & np.isfinite(dv.depth) & (dv.depth > 0) & np.isfinite(z) & (z > 0)
    p["sigma_true"] = float(np.median(z[valid] / dv.depth[valid])) if valid.any() else float(p["scale"])
    bp_cam = camera.centred if ranges.backproject_centred else camera
    stride = stride_for(int(mask.sum()), ranges.max_points)
    surface = _grid_surface(bp_cam, z, mask, stride, np.inf if mono else ranges.max_jump)
    pieces = ndimage.label(mask, structure=np.ones((3, 3)))[1]
    p.update({"stride_px": stride, "mask_pixels": int(mask.sum()), "liver_pixels": int(dv.liver.sum()),
              "mask_pieces": int(pieces), "glare_pixels": int((glare & dv.liver).sum())})
    if return_depth:
        return surface, mask, p, z
    return surface, mask, p
