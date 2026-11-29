"""Collision: frictionless contact between points on the liver surface and the boundary of its allowed space
(docs/MODEL.md, section 4). Contact points are never placed near fixed nodes: a contact on a node that cannot move has
zero compliance and the constraint solver divides by zero."""
from __future__ import annotations

import numpy as np

from simapp.domain.geometry import farthest_point_sample
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import PreparedCase, Quality
from simapp.ports.backend import ContactSpec, SceneSpec

M = "collision"


class Collision:
    name = M

    def parameters(self) -> list[Parameter]:
        return [
            Parameter(M, "enabled", "Collision", True, ParamKind.RESTART),
            Parameter(M, "points_final", "Contact points (Final)", 1500, ParamKind.RESTART, minimum=100, maximum=3000),
            Parameter(M, "points_interactive", "Contact points (Interactive)", 300, ParamKind.RESTART, minimum=50,
                      maximum=1500),
            Parameter(M, "alarm_distance", "Detection distance", 0.003, ParamKind.RESTART, unit="m",
                      display_unit="mm", display_scale=1e3),
            Parameter(M, "contact_distance", "Contact distance", 0.0005, ParamKind.RESTART, unit="m",
                      display_unit="mm", display_scale=1e3),
            Parameter(M, "keep_clear", "Keep clear of fixed nodes", 0.010, ParamKind.RESTART, unit="m",
                      display_unit="mm", display_scale=1e3),
            Parameter(M, "iterations", "Contact solver iterations", 100, ParamKind.RESTART, minimum=10, maximum=1000),
            Parameter(M, "tolerance", "Contact solver tolerance", 1e-6, ParamKind.RESTART),
        ]

    def requires(self, values: ParamValues) -> set[str]:
        return {"container"} if values[f"{M}.enabled"] else set()

    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        if not values[f"{M}.enabled"]:
            return
        n = values[f"{M}.points_final" if case.quality is Quality.FINAL else f"{M}.points_interactive"]
        scene.contact = ContactSpec(contact_points(case, scene, int(n), values[f"{M}.keep_clear"]), case.container,
                                    values[f"{M}.alarm_distance"], values[f"{M}.contact_distance"],
                                    int(values[f"{M}.iterations"]), values[f"{M}.tolerance"])


def contact_points(case: PreparedCase, scene: SceneSpec, n: int, keep_clear: float) -> np.ndarray:
    """n liver surface points spread evenly (farthest-point sampling from the lexicographically first point, so the
    choice is reproducible), excluding points within keep_clear of any fixed node."""
    v = case.liver_surface.vertices
    if scene.fixed:
        from scipy.spatial import cKDTree
        fixed = case.liver_volume.nodes[np.unique(np.concatenate([f.nodes for f in scene.fixed]))]
        v = v[cKDTree(fixed).query(v)[0] >= keep_clear]
    v = v[np.lexsort((v[:, 2], v[:, 1], v[:, 0]))]
    return v[farthest_point_sample(v, n)]
