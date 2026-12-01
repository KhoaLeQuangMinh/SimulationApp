"""Support regions: everything that holds the liver at specific places on its surface (docs/PLAN.md, section 6.7).

*Where* a region comes from (its provenance: segmentation, atlas, drawn by the user, default) is kept separate from
*how* it behaves (its kind). Regions are stored as patches on the liver surface, not as mesh node numbers, so the same
region fits the Interactive and the Final mesh.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Provenance(Enum):
    """Where a part of a prepared case came from (docs/PLAN.md, section 3.3)."""

    MEASURED = "measured"          # from this patient's CT
    TRANSFERRED = "transferred"    # from a reference patient (atlas)
    DEFAULT = "default"            # a documented typical value
    USER_DRAWN = "user_drawn"      # made in the support editor
    UNAVAILABLE = "unavailable"


class SupportKind(Enum):
    FIXED = "fixed"                # doesn't move
    SPRING = "spring"              # pulled back toward its CT position from any direction
    LIGAMENT = "ligament"          # pulled back only when moved away from its anchor (pull-only)
    SOFT_CONTACT = "soft_contact"  # pushed back only when pressed into the neighbour (press-only)


@dataclass(frozen=True)
class SurfacePatch:
    """A patch of liver surface: points on the surface (metres, liver-centred patient frame) and their area weights.

    Independent of any mesh: it is mapped to the nodes of whichever mesh is simulated (domain/patches.py, M1).
    """

    points: np.ndarray                 # (k, 3)
    weights: np.ndarray                # (k,), sums to 1 (area-based, possibly emphasised, e.g. the IVC's top)
    area: float = 0.0                  # m2, the patch's surface area (per-area stiffness uses it)


class AnchorMode(Enum):
    AWAY_FROM_SURFACE = "away_from_surface"    # pull-only along the inward surface normal (e.g. off the diaphragm)
    TOWARD_POINT = "toward_point"              # pull-only toward a fixed point (e.g. the duodenum)
    PER_POINT = "per_point"                    # one direction per patch point (set by the region source)


@dataclass(frozen=True)
class Anchor:
    mode: AnchorMode
    point: np.ndarray | None = None            # TOWARD_POINT: (3,)
    directions: np.ndarray | None = None       # PER_POINT: (k, 3) unit vectors, the direction that makes it taut


@dataclass(frozen=True)
class SupportRegion:
    name: str
    kind: SupportKind
    patch: SurfacePatch
    provenance: Provenance
    enabled: bool = True
    stiffness: float | None = None             # total, N/m (Spring, Ligament)
    stiffness_per_area: float | None = None    # N/m per m2 = tissue E / layer thickness (Spring, Soft contact)
    anchor: Anchor | None = None               # Ligament; Soft contact uses the outward normal
    clearance: float | None = None             # Soft contact: rigid boundary removed within this distance, m


@dataclass(frozen=True)
class SupportSet:
    regions: tuple[SupportRegion, ...] = field(default_factory=tuple)

    def names(self) -> tuple[str, ...]:
        return tuple(r.name for r in self.regions)
