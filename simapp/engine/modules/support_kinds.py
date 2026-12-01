"""How each kind of support region behaves (strategy pattern): one small class per SupportKind.

A behaviour turns a region into backend-neutral scene pieces (fixed nodes, spring groups, obstacle cut-outs) and
updates its spring groups every step:
    Fixed         fixed nodes
    Spring        springs to the CT position, both ways (always active while the region is on)
    Ligament      pull-only: a node's spring acts only while it has moved along its anchor direction (taut)
    Soft contact  press-only: acts only while the node presses into the neighbour (along the outward normal); the rigid
                  collision boundary under the region is removed, so the soft springs take over there

SOFA is unstable with per-node stiffness, so a region's nodes are split into groups of similar weight, each with one
stiffness (total stiffness x the group's mean node weight). Switching changes a group's node list, never stiffnesses
per node.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from simapp.domain.geometry import vertex_normals
from simapp.domain.support import AnchorMode, SupportKind, SupportRegion
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.ports.backend import FixedNodes, SceneSpec, SpringGroup


@dataclass
class Group:
    name: str
    nodes: np.ndarray                 # node indices
    share: float                      # mean node weight: per-node stiffness = region total x share
    directions: np.ndarray | None     # (n, 3) for switching groups: active while (x - x0) . direction > 0


@dataclass(frozen=True)
class NodeMap:
    nodes: np.ndarray                 # unique surface nodes covering the patch
    weights: np.ndarray               # summing to 1
    directions: np.ndarray | None     # (n, 3) unit, or None for both-way regions


def node_map(region: SupportRegion, case: PreparedCase) -> NodeMap:
    """The surface nodes under a region's patch, their weights and (for pull/press-only kinds) their directions."""
    mesh = case.liver_volume
    cand = mesh.surface_vertex_nodes                 # cand[i] is the node of liver_surface vertex i
    _, vi = cKDTree(mesh.nodes[cand]).query(region.patch.points)
    uniq, inv = np.unique(cand[vi], return_inverse=True)
    w = np.bincount(inv, weights=region.patch.weights, minlength=len(uniq))
    w = w / w.sum() if w.sum() > 0 else np.full(len(uniq), 1 / len(uniq))
    dirs = None
    a = region.anchor
    if region.kind is SupportKind.SOFT_CONTACT and (a is None or a.mode is not AnchorMode.PER_POINT):
        point_dirs = vertex_normals(case.liver_surface.vertices, case.liver_surface.triangles)[vi]   # outward
    elif a is None:
        point_dirs = None
    elif a.mode is AnchorMode.PER_POINT:
        point_dirs = a.directions
    elif a.mode is AnchorMode.AWAY_FROM_SURFACE:
        point_dirs = -vertex_normals(case.liver_surface.vertices, case.liver_surface.triangles)[vi]
    else:                                            # TOWARD_POINT: taut when moving away from the point
        point_dirs = region.patch.points - a.point
    if point_dirs is not None:
        dirs = np.zeros((len(uniq), 3))
        np.add.at(dirs, inv, point_dirs)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    return NodeMap(uniq, w, dirs)


def make_groups(name: str, m: NodeMap) -> list[Group]:
    """Split nodes into groups of similar weight (factor-of-2 bins around the median)."""
    level = np.round(np.log2(m.weights / np.median(m.weights))).astype(int)
    out = []
    for lev in np.unique(level):
        sel = level == lev
        out.append(Group(name if len(np.unique(level)) == 1 else f"{name}~{lev}", m.nodes[sel],
                         float(m.weights[sel].mean()), None if m.directions is None else m.directions[sel]))
    return out


class FixedBehaviour:
    def contribute(self, region, scene, case, total):
        scene.fixed.append(FixedNodes(region.name, node_map(region, case).nodes))
        return []

    def active(self, group, ctx):
        return group.nodes


class SpringBehaviour:
    """Both ways: every node of the region is always in its group."""

    def contribute(self, region, scene, case, total):
        groups = make_groups(region.name, node_map(region, case))
        for g in groups:
            scene.springs.append(SpringGroup(g.name, g.nodes, total * g.share))
        return groups

    def active(self, group, ctx):
        return group.nodes


class _Switching:
    """Pull-only / press-only: a node is active while it has moved along its direction."""

    def contribute(self, region, scene, case, total):
        groups = make_groups(region.name, node_map(region, case))
        for g in groups:
            scene.springs.append(SpringGroup(g.name, np.zeros(0, int), total * g.share))   # nothing active yet
        return groups

    def active(self, group, ctx):
        d = ctx.positions[group.nodes] - ctx.rest_positions[group.nodes]
        return group.nodes[np.einsum("ij,ij->i", d, group.directions) > 0]


class LigamentBehaviour(_Switching):
    pass


class SoftContactBehaviour(_Switching):
    """Also removes the rigid collision boundary under the region: the triangles tagged with this neighbour during
    preparation, or (for a drawn region) those within the clearance of the patch."""

    def contribute(self, region, scene, case, total):
        groups = super().contribute(region, scene, case, total)
        if case.container is not None:
            if region.name in case.container_owner_names:
                k = case.container_owner_names.index(region.name)
                scene.obstacle_removed.append(np.nonzero(case.container_owner == k)[0])
            elif region.clearance:
                c = case.container.vertices[case.container.triangles].mean(1)
                near = cKDTree(region.patch.points).query(c)[0] < region.clearance
                scene.obstacle_removed.append(np.nonzero(near)[0])
        return groups


BEHAVIOURS = {SupportKind.FIXED: FixedBehaviour(), SupportKind.SPRING: SpringBehaviour(),
              SupportKind.LIGAMENT: LigamentBehaviour(), SupportKind.SOFT_CONTACT: SoftContactBehaviour()}


def apply(groups: list[Group], behaviour, total: float, enabled: bool, ctx: StepContext) -> None:
    """Send each group's active nodes and stiffness to the backend (empty when the region is off)."""
    for g in groups:
        nodes = behaviour.active(g, ctx) if enabled else np.zeros(0, int)
        ctx.backend.set_spring_group(g.name, nodes, total * g.share)


__all__ = ["BEHAVIOURS", "Group", "NodeMap", "SceneSpec", "apply", "make_groups", "node_map"]
