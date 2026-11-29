"""How each kind of support region behaves (strategy pattern): one small class per SupportKind.

A behaviour turns an enabled region into backend-neutral scene pieces (fixed nodes, a spring group), and may update
them every step (pull-only / press-only switching). M2: Fixed. M3: Spring, Ligament, Soft contact.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from simapp.domain.params import ParamValues
from simapp.domain.patches import patch_to_nodes
from simapp.domain.support import SupportKind, SupportRegion
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.ports.backend import FixedNodes, SceneSpec


class SupportBehaviour(Protocol):
    def contribute(self, region: SupportRegion, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        ...

    def before_step(self, region: SupportRegion, ctx: StepContext) -> None: ...


def region_nodes(region: SupportRegion, case: PreparedCase) -> tuple[np.ndarray, np.ndarray]:
    """The surface nodes covering a region's patch, and their weights (summing to 1)."""
    mesh = case.liver_volume
    return patch_to_nodes(region.patch, mesh.nodes, candidates=mesh.surface_vertex_nodes)


class FixedBehaviour:
    """The region doesn't move (fixed nodes)."""

    def contribute(self, region, scene, case, values):
        nodes, _ = region_nodes(region, case)
        scene.fixed.append(FixedNodes(region.name, nodes))

    def before_step(self, region, ctx):
        pass


class NotYetBuilt:
    def __init__(self, kind: SupportKind):
        self.kind = kind

    def contribute(self, region, scene, case, values):
        raise NotImplementedError(f"support region '{region.name}': {self.kind.value} supports arrive in milestone M3")

    def before_step(self, region, ctx):
        pass


BEHAVIOURS: dict[SupportKind, SupportBehaviour] = {
    SupportKind.FIXED: FixedBehaviour(),
    SupportKind.SPRING: NotYetBuilt(SupportKind.SPRING),
    SupportKind.LIGAMENT: NotYetBuilt(SupportKind.LIGAMENT),
    SupportKind.SOFT_CONTACT: NotYetBuilt(SupportKind.SOFT_CONTACT),
}
