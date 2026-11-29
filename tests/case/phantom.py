"""A small synthetic TotalSegmentator-style case: body with skin, fat and a muscle wall; lungs; a liver touching the
IVC, the diaphragm, the stomach and the right kidney; portal vein, duodenum; two lumbar vertebrae. 3 mm voxels."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

SHAPE = (96, 96, 120)
SPACING = 3.0


def _ellipsoid(c, r):
    x, y, z = np.ogrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]]
    return ((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2 <= 1


def _cylinder_z(c, r, z0, z1):
    x, y, z = np.ogrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]]
    return (((x - c[0]) / r) ** 2 + ((y - c[1]) / r) ** 2 <= 1) & (z >= z0) & (z < z1)


def make_phantom(folder: Path, flip_x: bool = False) -> Path:
    """Write ct.nii.gz and segmentations/*.nii.gz. flip_x stores the same anatomy with the x axis reversed (an LPS-like
    orientation), to check that loading puts it back in the standard frame."""
    x, y, _ = np.ogrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]]
    ell = lambda rx, ry: ((x - 48) / rx) ** 2 + ((y - 46) / ry) ** 2 <= 1        # noqa: E731
    body, inner_skin, inner_fat, inner_wall = ell(42, 34), ell(41, 33), ell(37, 29), ell(34, 26)
    body = np.broadcast_to(body, SHAPE)
    ct = np.full(SHAPE, -1000, np.int16)
    ct[body] = 40                                                    # skin
    ct[np.broadcast_to(inner_skin, SHAPE)] = -100                    # subcutaneous fat
    ct[np.broadcast_to(inner_fat, SHAPE)] = 50                       # muscle wall
    ct[np.broadcast_to(inner_wall, SHAPE)] = -80                     # cavity fat
    masks = {
        "lung_lower_lobe_right": _ellipsoid((60, 46, 105), (16, 20, 22)),
        "lung_lower_lobe_left": _ellipsoid((34, 46, 105), (14, 20, 22)),
        "liver": _ellipsoid((57, 47, 70), (17, 14, 12)),
        "inferior_vena_cava": _cylinder_z((52, 31), 3, 25, 100),
        "portal_vein_and_splenic_vein": _cylinder_z((55, 50), 2, 44, 60),
        "stomach": _ellipsoid((33, 50, 70), (9, 9, 9)),
        "kidney_right": _ellipsoid((64, 33, 54), (6, 5, 8)),
        "duodenum": _ellipsoid((52, 54, 50), (4, 4, 4)),
        "vertebrae_L3": _cylinder_z((48, 20), 5, 30, 37),
        "vertebrae_L4": _cylinder_z((48, 20), 5, 22, 29),
    }
    inner = np.broadcast_to(inner_wall, SHAPE)
    masks = {k: m & inner for k, m in masks.items()}
    for k in ("inferior_vena_cava", "portal_vein_and_splenic_vein", "stomach", "kidney_right", "duodenum"):
        masks[k] &= ~masks["liver"]
    masks["lung_lower_lobe_right"] &= ~masks["liver"]
    for k, m in masks.items():
        ct[m] = -800 if k.startswith("lung") else (300 if k.startswith("vertebrae") else 60)
    affine = np.diag([SPACING, SPACING, SPACING, 1.0])
    if flip_x:
        affine[0, 0], affine[0, 3] = -SPACING, (SHAPE[0] - 1) * SPACING
        ct = ct[::-1]
        masks = {k: m[::-1] for k, m in masks.items()}
    (folder / "segmentations").mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(ct, affine), folder / "ct.nii.gz")
    for k, m in masks.items():
        nib.save(nib.Nifti1Image(m.astype(np.uint8), affine), folder / "segmentations" / f"{k}.nii.gz")
    return folder
