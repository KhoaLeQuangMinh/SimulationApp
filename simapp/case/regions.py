"""SegmentationRegionSource: the automatic support regions, found from segmented landmarks (provenance MEASURED).

This module finds *where* each region is and how it is oriented. It does not set stiffness: that is physics, owned by
the support module's parameters (docs/PLAN.md, section 6.7).

    ivc_pins          FIXED, off by default   liver within reach of the IVC (the "IVC pins" preset)
    ivc               SPRING                  same patch; the top section (hepatic veins) weighted x3
    bare_area         SPRING                  diaphragm contact right of and behind the IVC, above the right kidney
    right_triangular  LIGAMENT                the most lateral part of the bare area
    left_triangular   LIGAMENT                diaphragm contact in the leftmost part of the left lobe
    hepatoduodenal    LIGAMENT                the hilum; taut when moving away from the duodenum
    stomach           SOFT_CONTACT            surface touching the stomach
    kidney_fat        SOFT_CONTACT            surface touching the right kidney / adrenal
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from simapp.case.anatomy_names import CONTACT_NAMES, SOFT_NEIGHBOURS
from simapp.case.loader import CaseVolume
from simapp.domain.geometry import vertex_areas, vertex_normals
from simapp.domain.patches import patch_from_vertices
from simapp.domain.support import Anchor, AnchorMode, Provenance, SupportKind, SupportRegion, SupportSet


@dataclass(frozen=True)
class RegionSettings:
    ivc_reach_mm: float = 5.0          # liver within this of the IVC (contact class reach; documentation)
    ivc_upper_mm: float = 25.0         # top of the retrohepatic IVC: where the hepatic veins join
    ivc_upper_weight: float = 3.0
    left_tip_mm: float = 25.0          # left triangular: diaphragm contact in the leftmost part of the left lobe
    right_tip_percentile: float = 85.0  # right triangular: the most lateral 15 % of the bare area
    near_liver_mm: float = 5.0         # IVC voxels this close to the liver define the retrohepatic IVC


def _cls(name: str) -> int:
    return CONTACT_NAMES.index(name)


def segmentation_regions(vol: CaseVolume, vertices_mm: np.ndarray, vertices_m: np.ndarray, triangles: np.ndarray,
                         classes: np.ndarray, s: RegionSettings = RegionSettings()) -> tuple[SupportSet, dict]:
    """Support regions on one liver surface. vertices_mm: world mm (for the CT); vertices_m: liver-centred metres
    (stored in the patches). Returns the regions and a summary (vertex counts, areas in cm2)."""
    v = vertices_mm
    area = vertex_areas(vertices_m, triangles)                       # m2
    nrm = vertex_normals(vertices_m, triangles)                      # outward
    liver = vol.mask("liver")
    near = ndi.distance_transform_edt(~liver, sampling=vol.spacing) < s.near_liver_mm
    ivc_vox = vol.to_world(np.argwhere(vol.mask("inferior_vena_cava") & near))
    kidney = vol.mask("kidney_right")

    ivc = classes == _cls("bare area (IVC)")
    diaph = classes == _cls("diaphragm")
    hilum = classes == _cls("hilum (portal vein)")
    bare = diaph.copy()
    if len(ivc_vox):
        bare &= (v[:, 0] > ivc_vox[:, 0].mean()) & (v[:, 1] < ivc_vox[:, 1].max())
    if kidney.any():
        bare &= v[:, 2] > vol.to_world(np.argwhere(kidney))[:, 2].max()
    right_tri = bare & (v[:, 0] >= np.percentile(v[bare, 0], s.right_tip_percentile)) if bare.any() else bare
    bare &= ~right_tri
    left_tri = diaph & (v[:, 0] <= v[:, 0].min() + s.left_tip_mm)
    upper = ivc & (v[:, 2] > ivc_vox[:, 2].max() - s.ivc_upper_mm) if len(ivc_vox) else np.zeros_like(ivc)
    ivc_weight = np.where(upper, s.ivc_upper_weight, 1.0)

    # Hilum: pull-only away from the duodenum (direction from the nearest duodenum voxel to each point)
    away = np.zeros_like(vertices_m)
    duod = vol.mask("duodenum")
    if hilum.any() and duod.any():
        ijk = vol.to_voxel(v[hilum])
        lo = np.maximum(np.minimum(ijk.min(0), np.argwhere(duod).min(0)) - 2, 0)
        hi = np.minimum(np.maximum(ijk.max(0), np.argwhere(duod).max(0)) + 3, vol.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        _, idx = ndi.distance_transform_edt(~duod[sl], sampling=vol.spacing, return_indices=True)
        loc = ijk - lo
        anchor = vol.to_world(idx[:, loc[:, 0], loc[:, 1], loc[:, 2]].T + lo)
        d = v[hilum] - anchor
        away[hilum] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def region(name, kind, sel, weight=None, directions=None):
        if not sel.any():
            return None
        anchor = None if directions is None else Anchor(AnchorMode.PER_POINT, directions=directions[sel].copy())
        return SupportRegion(name, kind, patch_from_vertices(vertices_m, area, sel, weight), Provenance.MEASURED,
                             enabled=kind is not SupportKind.FIXED, anchor=anchor)

    soft = {name: np.isin(classes, [_cls(c) for c in _soft_classes(name)]) for name in SOFT_NEIGHBOURS}
    candidates = [
        region("ivc_pins", SupportKind.FIXED, ivc),
        region("ivc", SupportKind.SPRING, ivc, ivc_weight),
        region("bare_area", SupportKind.SPRING, bare),
        region("right_triangular", SupportKind.LIGAMENT, right_tri, directions=-nrm),
        region("left_triangular", SupportKind.LIGAMENT, left_tri, directions=-nrm),
        region("hepatoduodenal", SupportKind.LIGAMENT, hilum, directions=away),
        *(region(name, SupportKind.SOFT_CONTACT, sel, directions=nrm) for name, sel in soft.items()),
    ]
    regions = tuple(r for r in candidates if r is not None)
    summary = {name: {"vertices": int(sel.sum()), "area_cm2": round(float(area[sel].sum() * 1e4), 1)}
               for name, sel in [("ivc", ivc), ("bare_area", bare), ("right_triangular", right_tri),
                                 ("left_triangular", left_tri), ("hepatoduodenal", hilum), *soft.items()]}
    return SupportSet(regions), summary


def _soft_classes(region_name: str) -> list[str]:
    return {"stomach": ["stomach"], "kidney_fat": ["right kidney / adrenal"]}[region_name]
