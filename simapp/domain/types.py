"""Data types passed between the layers. Data only: no behaviour beyond trivial accessors.

Coordinates: the standard patient frame (x toward the patient's right, y toward the front, z toward the head), in
metres, centred on the liver. `PreparedCase.centre` gives the offset back to the CT's world millimetres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

from simapp.domain.support import Provenance, SupportSet


class Quality(Enum):
    INTERACTIVE = "interactive"    # coarse and fast: for exploring
    FINAL = "final"                # fine and exact: for results


@dataclass(frozen=True)
class CaseRef:
    """Which patient: a name and where its data lives."""

    name: str
    path: Path


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray            # (n, 3) metres
    triangles: np.ndarray           # (m, 3) vertex indices


@dataclass(frozen=True)
class TetMesh:
    nodes: np.ndarray               # (n, 3) metres
    tetrahedra: np.ndarray          # (m, 4) node indices
    surface_triangles: np.ndarray   # (k, 3) node indices of the outer surface
    surface_vertex_nodes: np.ndarray | None = None   # (s,) node index of each liver_surface vertex (they coincide)


@dataclass(frozen=True)
class SurfaceLabels:
    """What each liver surface vertex touches on the CT (index into `names`)."""

    classes: np.ndarray             # (n,) int
    names: tuple[str, ...]


@dataclass(frozen=True)
class LeakMap:
    """Distance (m) outside the space the liver may occupy, on the CT grid; 0 inside. Used by the leak measure."""

    distance: np.ndarray            # (i, j, k)
    world_to_voxel: np.ndarray      # (4, 4), liver-centred metres -> voxel indices


@dataclass(frozen=True)
class FullResolution:
    """The liver at the CT's resolution, for training data (liver-centred metres, like PreparedCase)."""

    surface: Mesh                   # the CT-resolution surface (~1.5 mm)
    volume: TetMesh                 # a tetrahedral volume whose boundary is that surface, reduced (~3.5 mm)


@dataclass(frozen=True)
class PreparedCase:
    """A patient, ready to simulate at one quality level. Produced by a CaseProvider; never by the engine."""

    ref: CaseRef
    quality: Quality
    centre: np.ndarray                                      # (3,) CT world millimetres of the liver-centred origin
    liver_surface: Mesh
    liver_volume: TetMesh
    labels: SurfaceLabels
    support_regions: SupportSet
    anatomy: dict[str, Mesh] = field(default_factory=dict)  # display meshes: organs, bones, wall, diaphragm, skin
    colours: dict[str, str] = field(default_factory=dict)   # anatomy name -> hex colour
    opacities: dict[str, float] = field(default_factory=dict)
    container: Mesh | None = None                           # boundary of the space the liver may occupy
    container_owner: np.ndarray | None = None               # (triangles,) index into container_owner_names, or -1
    container_owner_names: tuple[str, ...] = ()             # soft neighbours the container triangles lie against
    contents_density: float | None = None                   # kg/m3, mobile abdominal contents
    gas_points: np.ndarray | None = None                    # (p, 3) points the gas can displace
    gas_point_volume: float | None = None                   # m3 represented by each gas point
    landmarks: dict[str, np.ndarray] = field(default_factory=dict)    # e.g. "umbilicus", "bed"
    leak_map: LeakMap | None = None
    provenance: dict[str, Provenance] = field(default_factory=dict)   # part name -> where it came from
