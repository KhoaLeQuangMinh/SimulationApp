"""The preparation steps (docs/PLAN.md, section 5). Each is one small class: what it needs, its PREPARE parameters,
and a run() that calls one unit. Steps never read files or each other directly: the pipeline gives them the volume
and the outputs of the steps they require."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from simapp.case import anatomy_names as names
from simapp.case.anatomy import anatomy_meshes
from simapp.case.container import allowed_space, container_surface, soft_owner
from simapp.case.derived.body import BODY_HU, body_mask
from simapp.case.derived.diaphragm import abdomen_below, diaphragm_height, diaphragm_voxels
from simapp.case.derived.wall import derive_wall
from simapp.case.labelling import classify_surface
from simapp.case.landmarks import bed_point, umbilicus
from simapp.case.leakmap import leak_map
from simapp.case.loader import CaseVolume
from simapp.case.meshing.simplify import is_closed_manifold, simplify
from simapp.case.meshing.surface import mask_to_surface
from simapp.case.meshing.tetra import surface_on_nodes, tetrahedralise
from simapp.case.regions import RegionSettings, segmentation_regions
from simapp.case.surroundings import surroundings
from simapp.domain.geometry import orient_outward
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import Quality

MODULE = "prepare"


@dataclass
class StepContext:
    volume: Callable[[], CaseVolume]        # opened on first use: cached steps never load the CT
    quality: Quality
    values: ParamValues
    inputs: dict[str, Any] = field(default_factory=dict)

    def value(self, name: str):
        return self.values[f"{MODULE}.{name}"]


class PrepStep(Protocol):
    name: str
    requires: tuple[str, ...]
    per_quality: bool
    version: str

    def parameters(self) -> list[Parameter]: ...

    def run(self, ctx: StepContext) -> Any: ...


def _p(name, label, default, unit="", **kw) -> Parameter:
    return Parameter(MODULE, name, label, default, ParamKind.PREPARE, unit=unit, **kw)


def _register_derived(vol: CaseVolume, inputs: dict[str, Any]) -> None:
    """Make the derived masks available to units that look them up by name ("@wall", "@diaphragm")."""
    if "wall" in inputs:
        vol.derived["@wall"] = inputs["wall"].wall
    if "diaphragm" in inputs:
        vol.derived["@diaphragm"] = diaphragm_voxels(inputs["diaphragm"]["height"], vol.shape)


class _Step:
    requires: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()      # settings declared by another step that this step also reads (part of its key)
    per_quality = False
    version = "1"

    def parameters(self) -> list[Parameter]:
        return []


class FrameStep(_Step):
    """The liver-centred origin: the liver mask's centroid (the same for every quality level)."""
    name = "frame"

    def run(self, ctx):
        vol = ctx.volume()
        return {"centre_mm": vol.to_world(np.argwhere(vol.mask("liver")).mean(0)[None])[0]}


class BodyStep(_Step):
    name = "body"

    def parameters(self):
        return [_p("body_hu", "Body threshold", BODY_HU, "HU", source="air vs tissue")]

    def run(self, ctx):
        return {"body": body_mask(ctx.volume().ct, ctx.value("body_hu"))}


class WallStep(_Step):
    name = "wall"
    requires = ("body",)

    def run(self, ctx):
        vol = ctx.volume()
        return derive_wall(vol.ct, vol.spacing, ctx.inputs["body"]["body"], vol.union(names.ORGANS),
                           vol.union(names.WALL_STRUCTURES))


class DiaphragmStep(_Step):
    name = "diaphragm"
    requires = ("wall",)

    def run(self, ctx):
        vol = ctx.volume()
        return {"height": diaphragm_height(vol.union(names.THORAX), ctx.inputs["wall"].cavity, vol.spacing)}


class AbdomenStep(_Step):
    name = "abdomen"
    requires = ("wall", "diaphragm")

    def run(self, ctx):
        return {"abdomen": abdomen_below(ctx.inputs["wall"].cavity, ctx.inputs["diaphragm"]["height"])}


class AnatomyStep(_Step):
    name = "anatomy"
    requires = ("body", "wall", "diaphragm")

    def run(self, ctx):
        return anatomy_meshes(ctx.volume(), ctx.inputs["body"]["body"], ctx.inputs["wall"].wall,
                              ctx.inputs["diaphragm"]["height"])


class LiverSurfaceStep(_Step):
    name = "liver_surface"
    per_quality = True

    def parameters(self):
        return [_p("liver_triangles_final", "Liver surface triangles (Final)", 6000, minimum=1000, maximum=40000),
                _p("liver_triangles_interactive", "Liver surface triangles (Interactive)", 2000, minimum=500,
                   maximum=10000),
                _p("liver_smoothing", "Liver mask smoothing", 1.0, "voxel", minimum=0.0, maximum=3.0)]

    def run(self, ctx):
        n = ctx.value("liver_triangles_final" if ctx.quality is Quality.FINAL else "liver_triangles_interactive")
        r = mask_to_surface(ctx.volume().mask("liver"), ctx.volume().to_world, int(n),
                            smooth=ctx.value("liver_smoothing"), keep_closed=True)
        if r is None or not is_closed_manifold(r[1]):
            raise ValueError("the liver surface is not closed; it cannot be filled with tetrahedra")
        return {"vertices_mm": r[0], "triangles": r[1]}


class LiverSurfaceFullStep(_Step):
    """The liver surface at the CT's own resolution (~1.5 mm; smoothed like the simulation surface, not reduced). The
    training export carries it through the deformation: the full-resolution intraoperative mesh."""
    name = "liver_surface_full"
    uses = (f"{MODULE}.liver_smoothing",)

    def run(self, ctx):
        r = mask_to_surface(ctx.volume().mask("liver"), ctx.volume().to_world, 10**9,
                            smooth=ctx.value("liver_smoothing"), keep_closed=True)
        if r is None or not is_closed_manifold(r[1]):
            raise ValueError("the full-resolution liver surface is not closed")
        return {"vertices_mm": r[0], "triangles": r[1]}


class ExportVolumeStep(_Step):
    """A tetrahedral liver volume for training data (PIVOTS reads its outer surface and the points inside). Its
    boundary is the full-resolution surface reduced to ~3.5 mm triangles (within 0.05 mm of it), finer than the 5 mm
    PIVOTS resamples to; the inside grows to the element size. Built once per case; each sample moves its nodes."""
    name = "export_volume"
    requires = ("liver_surface_full", "frame")

    def parameters(self):
        return [_p("export_boundary_triangles", "Training volume: boundary triangles", 20000, minimum=5000,
                   maximum=120000),
                _p("export_element_mm", "Training volume: largest inner element", 6.0, "mm", minimum=3.0,
                   maximum=15.0)]

    def run(self, ctx):
        full = ctx.inputs["liver_surface_full"]
        v, f = simplify(full["vertices_mm"], full["triangles"], int(ctx.value("export_boundary_triangles")),
                        keep_closed=True)
        f = orient_outward(v, f)
        v_m = (v - ctx.inputs["frame"]["centre_mm"]) / 1000.0
        spacing = float(np.linalg.norm(v_m[f] - v_m[np.roll(f, 1, axis=1)], axis=2).mean())
        nodes, tets = tetrahedralise(v_m, f, ctx.value("export_element_mm") / 1000.0, min_size=0.5 * spacing,
                                     algorithm=10, remove_slivers=True)
        tri, vertex_nodes = surface_on_nodes(v_m, f, nodes, tets)
        return {"nodes": nodes, "tetrahedra": tets, "surface_triangles": tri, "surface_vertex_nodes": vertex_nodes}


class LiverVolumeStep(_Step):
    name = "liver_volume"
    requires = ("liver_surface", "frame")
    per_quality = True
    version = "2"          # also returns the node of each surface vertex

    def parameters(self):
        return [_p("element_mm_final", "Tetrahedron size (Final)", 8.0, "mm", minimum=3.0, maximum=20.0),
                _p("element_mm_interactive", "Tetrahedron size (Interactive)", 15.0, "mm", minimum=6.0,
                   maximum=30.0)]

    def run(self, ctx):
        s = ctx.inputs["liver_surface"]
        v_m = (s["vertices_mm"] - ctx.inputs["frame"]["centre_mm"]) / 1000.0
        size = ctx.value("element_mm_final" if ctx.quality is Quality.FINAL else "element_mm_interactive") / 1000.0
        nodes, tets = tetrahedralise(v_m, s["triangles"], size)
        tri, vertex_nodes = surface_on_nodes(v_m, s["triangles"], nodes, tets)
        return {"nodes": nodes, "tetrahedra": tets, "surface_triangles": tri, "surface_vertex_nodes": vertex_nodes}


class LabelsStep(_Step):
    name = "labels"
    requires = ("liver_surface", "wall", "diaphragm")
    per_quality = True

    def run(self, ctx):
        vol = ctx.volume()
        _register_derived(vol, ctx.inputs)
        return {"classes": classify_surface(vol, ctx.inputs["liver_surface"]["vertices_mm"])}


class ContainerStep(_Step):
    name = "container"
    requires = ("abdomen", "wall")

    def parameters(self):
        return [_p("container_margin_mm", "Collision boundary margin around the liver", 60.0, "mm"),
                _p("container_level", "Collision boundary level", 0.3, help="0.5 = on the mask edge; lower = outside"),
                _p("container_triangles", "Collision boundary triangles", 40000),
                _p("soft_owner_mm", "Soft-neighbour boundary distance", 3.0, "mm")]

    def run(self, ctx):
        vol = ctx.volume()
        allowed = allowed_space(vol, ctx.inputs["abdomen"]["abdomen"], ctx.inputs["wall"].wall)
        v, f = container_surface(vol, allowed, ctx.value("container_margin_mm"), ctx.value("container_level"),
                                 int(ctx.value("container_triangles")))
        owner, owner_names = soft_owner(vol, v, f, ctx.value("soft_owner_mm"))
        return {"allowed": allowed, "vertices_mm": v, "triangles": f, "owner": owner, "owner_names": owner_names}


class RegionsStep(_Step):
    name = "regions"
    requires = ("liver_surface", "labels", "frame")
    per_quality = True
    version = "2"          # patches carry their surface area

    def parameters(self):
        d = RegionSettings()
        return [_p("ivc_upper_mm", "IVC upper section (hepatic veins)", d.ivc_upper_mm, "mm"),
                _p("ivc_upper_weight", "IVC upper section weight", d.ivc_upper_weight),
                _p("left_tip_mm", "Left triangular: leftmost part of the left lobe", d.left_tip_mm, "mm"),
                _p("right_tip_percentile", "Right triangular: lateral part of the bare area", d.right_tip_percentile,
                   "%")]

    def run(self, ctx):
        s = ctx.inputs["liver_surface"]
        v_m = (s["vertices_mm"] - ctx.inputs["frame"]["centre_mm"]) / 1000.0
        settings = RegionSettings(ivc_upper_mm=ctx.value("ivc_upper_mm"),
                                  ivc_upper_weight=ctx.value("ivc_upper_weight"),
                                  left_tip_mm=ctx.value("left_tip_mm"),
                                  right_tip_percentile=ctx.value("right_tip_percentile"))
        support, summary = segmentation_regions(ctx.volume(), s["vertices_mm"], v_m, s["triangles"],
                                                ctx.inputs["labels"]["classes"], settings)
        return {"support": support, "summary": summary}


class SurroundingsStep(_Step):
    name = "surroundings"
    requires = ("abdomen",)

    def parameters(self):
        return [_p("gas_point_step", "Gas points: every Nth voxel", 2)]

    def run(self, ctx):
        return surroundings(ctx.volume(), ctx.inputs["abdomen"]["abdomen"], int(ctx.value("gas_point_step")))


class LandmarksStep(_Step):
    name = "landmarks"
    requires = ("body",)
    version = "2"          # bed level measured in world coordinates

    def run(self, ctx):
        vol, body = ctx.volume(), ctx.inputs["body"]["body"]
        return {"umbilicus_mm": umbilicus(vol, body), "bed_mm": bed_point(vol, body)}


class LeakMapStep(_Step):
    name = "leak_map"
    requires = ("container", "frame")

    def parameters(self):
        return [_p("leak_map_margin_mm", "Leak map margin around the liver", 80.0, "mm")]

    def run(self, ctx):
        dist, transform = leak_map(ctx.volume(), ctx.inputs["container"]["allowed"],
                                   ctx.inputs["frame"]["centre_mm"], ctx.value("leak_map_margin_mm"))
        return {"distance": dist, "world_to_voxel": transform}


ALL_STEPS: tuple[PrepStep, ...] = (FrameStep(), BodyStep(), WallStep(), DiaphragmStep(), AbdomenStep(), AnatomyStep(),
                                   LiverSurfaceStep(), LiverVolumeStep(), LabelsStep(), ContainerStep(), RegionsStep(),
                                   SurroundingsStep(), LandmarksStep(), LeakMapStep(), LiverSurfaceFullStep(),
                                   ExportVolumeStep())
