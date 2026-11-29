"""Support from the surrounding abdominal contents, treated as a fluid: hydrostatic pressure on the liver surface.

p = rho * g * (h_top - h) below the gas level (wet), 0 above it (dry). The area-mean pressure is then removed: a
uniform pressure on a closed surface has no net force and would only compress the liver; the real background pressure
(abdominal / CO2) is carried by its near-incompressibility. Fully wet, the net force equals Archimedes' buoyancy.
"""
from __future__ import annotations

import numpy as np

from simapp.domain.geometry import face_area_normals, signed_volume
from simapp.domain.gravity import G


def outward(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Triangles wound so normals point outward (checked on the given, closed shape)."""
    return triangles if signed_volume(vertices, triangles) >= 0 else triangles[:, ::-1].copy()


def top_level(vertices: np.ndarray, up: np.ndarray) -> float:
    """Reference height without gas: the top of the liver (only the area-mean-free part of the pressure matters)."""
    return float((vertices @ up).max())


def hydrostatic_forces(vertices: np.ndarray, triangles: np.ndarray, density: float, up: np.ndarray, h_top: float,
                       scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(forces on the vertices, N; dry mask per vertex). `triangles` must be outward-wound; `scale` ramps the load."""
    an = face_area_normals(vertices, triangles)                # area-weighted outward normals
    area = np.linalg.norm(an, axis=1)
    h = vertices[triangles].mean(1) @ up
    wet = h <= h_top
    p = np.where(wet, density * G * (h_top - h), 0.0)
    p -= (p * area).sum() / area.sum()
    f_face = -(p * scale)[:, None] * an                         # pressure pushes inward
    f = np.zeros_like(vertices, dtype=float)
    for i in range(3):
        np.add.at(f, triangles[:, i], f_face / 3.0)
    dry = np.ones(len(vertices), bool)
    for i in range(3):
        dry[triangles[wet, i]] = False
    return f, dry
