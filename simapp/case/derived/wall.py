"""The abdominal and chest wall (TotalSegmentator has no wall class), from the CT and the masks it does have.

Per axial slice, 720 rays from the body's centre are walked inward from the skin:
skin -> subcutaneous fat (-190..-30 HU) -> wall (tissue above -30 HU or a segmented bone / back muscle; fat gaps under
4.5 mm between muscle layers allowed, unsegmented tissue capped at WALL_MAX_MM) -> cavity (an organ, air, or a long
run of inner fat). Each ray's wall start and end are cleaned of outliers against neighbouring rays and slices, then
smoothed, so one missing pixel of muscle cannot open the wall. Voxel indices of the CT, standard patient frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

FAT_HU = (-190, -30)
TISSUE_HU = -30            # muscle, skin, fibrous tissue, bone: above this (and not air)
WALL_MAX_MM = 30.0         # wall muscles are 5-20 mm thick; deeper unsegmented tissue is not wall
N_RAYS, STEP = 720, 0.5    # rays per slice, sample spacing along a ray (voxels)
SKIN_VOX = 2.0             # skin thickness
FAT_GAP_VOX = 3.0          # fat inside the wall shorter than this (between muscle layers) is still wall
FASCIA_VOX = 3.0           # a tissue run shorter than this inside the fat is a fascia, not the wall
OUTLIER_VOX = 6.0          # a ray ending this far (9 mm) from its neighbours' median is an outlier
MIN_SLICE_VOXELS = 500     # slices with less body than this are skipped

OUT, FAT, TIS, WSEG, ORG, AIR = range(6)     # voxel classes along a ray


@dataclass
class WallLayers:
    subcutaneous_fat: np.ndarray   # bool volume
    wall: np.ndarray               # bool volume: muscle + bone layer
    cavity: np.ndarray             # bool volume: inside the wall (thorax + abdomen)


def _walk(cls: np.ndarray, max_tissue: int) -> tuple[np.ndarray, np.ndarray]:
    """cls: (rays, samples) classes from the skin side inward. Per ray, the (start, end) sample of the wall; NaN where
    a ray never enters the body."""
    rays, samples = cls.shape
    state = np.zeros(rays, np.int8)          # 0 outside, 1 skin, 2 fat, 3 wall, 4 done
    count = np.zeros(rays, int)
    gap = np.zeros(rays, int)
    tis = np.zeros(rays, int)
    w0 = np.full(rays, np.nan)
    w1 = np.full(rays, np.nan)
    skin_n, gap_n, fascia_n = int(SKIN_VOX / STEP), int(FAT_GAP_VOX / STEP), int(FASCIA_VOX / STEP)
    for k in range(samples):
        c = cls[:, k]
        s0 = (state == 0) & (c != OUT)
        state[s0] = 1
        count[s0] = 0
        s1 = state == 1
        count[s1] += 1
        state[s1 & (count >= skin_n)] = 2
        s2 = state == 2
        hit_wall = s2 & ((c == TIS) | (c == WSEG))
        hit_inside = s2 & ((c == ORG) | (c == AIR))
        state[hit_wall] = 3
        w0[hit_wall] = k
        gap[hit_wall] = 0
        tis[hit_wall] = 0
        state[hit_inside] = 4                 # no wall on this ray (organ right under the fat)
        w0[hit_inside] = k
        w1[hit_inside] = k
        s3 = (state == 3) & ~hit_wall
        inside = s3 & ((c == ORG) | (c == AIR))
        w1[inside] = k
        state[inside] = 4
        fat = s3 & (c == FAT)
        gap[fat] += 1
        long_gap = fat & (gap > gap_n)
        fascia = long_gap & ((k - gap - w0) < fascia_n)        # a thin tissue line inside the fat: keep going
        state[fascia] = 2
        ended = long_gap & ~fascia
        w1[ended] = k - gap[ended]
        state[ended] = 4
        musc = s3 & ((c == TIS) | (c == WSEG))
        gap[musc] = 0
        tis[s3 & (c == TIS)] += 1
        capped = s3 & (tis > max_tissue)
        w1[capped] = k
        state[capped] = 4
    w1[state == 3] = samples - 1
    return w0, w1


def _smooth_polar(r: np.ndarray) -> np.ndarray:
    """r: (slices, rays) radii, NaN = unknown. Fill around each slice, reject outlier rays, then median + gaussian
    smooth over angle and z."""
    out = r.copy()
    ang = np.arange(r.shape[1])
    for z in range(r.shape[0]):
        ok = ~np.isnan(out[z])
        if ok.sum() >= 3:
            out[z] = np.interp(ang, ang[ok], out[z, ok], period=r.shape[1])
    has = ~np.isnan(out).any(1)
    if not has.any():
        return out
    # Reject rays far from their neighbours (e.g. the fat wedge around the round ligament at the front midline)
    wide = 30
    padded = np.concatenate([out[has][:, -wide:], out[has], out[has][:, :wide]], axis=1)
    med = ndi.median_filter(padded, size=(5, 2 * wide + 1), mode="nearest")[:, wide:-wide]
    rows = out[has]
    rows[np.abs(rows - med) > OUTLIER_VOX] = np.nan
    for i in range(len(rows)):
        ok = ~np.isnan(rows[i])
        rows[i] = np.interp(ang, ang[ok], rows[i, ok], period=r.shape[1])
    out[has] = rows
    sm = out.copy()
    pad = 8                                    # wrap the angle by hand (the median filter can't mix modes)
    wrapped = np.concatenate([out[has][:, -pad:], out[has], out[has][:, :pad]], axis=1)
    sm[has] = ndi.median_filter(wrapped, size=(5, 9), mode="nearest")[:, pad:-pad]
    sm[has] = ndi.gaussian_filter(sm[has], sigma=(1.0, 2.0), mode=("nearest", "wrap"))
    return sm


def derive_wall(ct: np.ndarray, spacing: np.ndarray, body: np.ndarray, organs: np.ndarray,
                wall_structures: np.ndarray) -> WallLayers:
    cls = np.full(ct.shape, OUT, np.int8)
    cls[body & (ct > TISSUE_HU)] = TIS
    cls[body & (ct >= FAT_HU[0]) & (ct <= FAT_HU[1])] = FAT
    cls[body & (ct < FAT_HU[0])] = AIR
    cls[wall_structures] = WSEG
    cls[organs & ~wall_structures] = ORG
    max_tissue = int(WALL_MAX_MM / spacing[0] / STEP)

    nx, ny, nz = ct.shape
    theta = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    dirs = np.c_[np.cos(theta), np.sin(theta)]
    rmax = np.hypot(nx, ny)
    radii = np.arange(rmax, 0, -STEP)                       # from outside inward
    centres = np.full((nz, 2), np.nan)
    r0 = np.full((nz, N_RAYS), np.nan)
    r1 = np.full((nz, N_RAYS), np.nan)
    for z in range(nz):
        b = body[:, :, z]
        if b.sum() < MIN_SLICE_VOXELS:
            continue
        c = np.argwhere(b).mean(0)
        centres[z] = c
        px = np.rint(c[0] + dirs[:, None, 0] * radii[None]).astype(int)
        py = np.rint(c[1] + dirs[:, None, 1] * radii[None]).astype(int)
        inb = (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
        ray = np.full(px.shape, OUT, np.int8)
        ray[inb] = cls[px[inb], py[inb], z]
        w0, w1 = _walk(ray, max_tissue)
        r0[z] = rmax - w0 * STEP
        r1[z] = rmax - w1 * STEP
    r0, r1 = _smooth_polar(r0), _smooth_polar(r1)

    sat = np.zeros_like(body)
    wall = np.zeros_like(body)
    cavity = np.zeros_like(body)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    for z in range(nz):
        if np.isnan(centres[z]).any() or np.isnan(r1[z]).any():
            continue
        dx, dy = gx - centres[z, 0], gy - centres[z, 1]
        rr = np.hypot(dx, dy)
        a = (np.arctan2(dy, dx) % (2 * np.pi)) / (2 * np.pi) * N_RAYS
        i0 = np.floor(a).astype(int) % N_RAYS
        i1 = (i0 + 1) % N_RAYS
        f = a - np.floor(a)
        rin = r1[z, i0] * (1 - f) + r1[z, i1] * f
        rout = r0[z, i0] * (1 - f) + r0[z, i1] * f
        b = body[:, :, z]
        cavity[:, :, z] = b & (rr <= rin)
        wall[:, :, z] = (b & (rr > rin) & (rr <= rout + 0.5) & ~organs[:, :, z] & (cls[:, :, z] != FAT)) | \
            (b & (rr > rin) & wall_structures[:, :, z])
        sat[:, :, z] = b & (rr > rout) & ~wall[:, :, z]
    # Segmented bones and back/hip muscles are always wall (the smoothing can round off the spine's bulge)
    wall |= wall_structures & body
    cavity &= ~wall_structures
    lab, n = ndi.label(cavity)
    if n:
        cavity = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return WallLayers(sat, wall, cavity)
