"""PipelineCaseProvider: the adapter behind the CaseProvider port. It finds TotalSegmentator cases under a data root,
prepares them with the cached pipeline and assembles the PreparedCase the engine uses (metres, liver-centred)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simapp.case.anatomy_names import CONTACT_NAMES, LIVER_COLOUR
from simapp.case.cache import Cache
from simapp.case.loader import CaseVolume, fingerprint
from simapp.case.pipeline import Pipeline
from simapp.case.steps import ALL_STEPS
from simapp.domain.params import Parameter, ParamValues
from simapp.domain.support import Provenance
from simapp.domain.types import CaseRef, FullResolution, LeakMap, Mesh, PreparedCase, Quality, SurfaceLabels, TetMesh
from simapp.ports.case_provider import Progress

TARGETS = ["frame", "anatomy", "liver_surface", "liver_volume", "labels", "container", "regions", "surroundings",
           "landmarks", "leak_map"]


class PipelineCaseProvider:
    def __init__(self, data_root: Path, cache_root: Path):
        self.data_root = Path(data_root)
        self.pipeline = Pipeline(ALL_STEPS, Cache(cache_root))

    # -- CaseProvider ---------------------------------------------------------------------------------------------
    def available_cases(self) -> list[CaseRef]:
        return [CaseRef(p.name, p) for p in sorted(self.data_root.iterdir()) if (p / "ct.nii.gz").exists()]

    def preparation_parameters(self) -> list[Parameter]:
        return [p for s in self.pipeline.steps.values() for p in s.parameters()]

    def is_prepared(self, ref: CaseRef, quality: Quality, values: ParamValues) -> bool:
        keys = self.pipeline.keys(fingerprint(ref.path), quality, self.complete(values))
        return self.pipeline.is_cached(ref.name, keys, TARGETS)

    def prepare(self, ref: CaseRef, quality: Quality, values: ParamValues,
                progress: Progress = lambda s, f: None) -> PreparedCase:
        values = self.complete(values)
        keys = self.pipeline.keys(fingerprint(ref.path), quality, values)
        out = self.pipeline.run(ref.name, lambda: CaseVolume(ref.path), keys, quality, values, TARGETS, progress)
        return assemble(ref, quality, out)

    def full_resolution(self, ref: CaseRef, values: ParamValues) -> FullResolution:
        values = self.complete(values)
        keys = self.pipeline.keys(fingerprint(ref.path), Quality.FINAL, values)
        out = self.pipeline.run(ref.name, lambda: CaseVolume(ref.path), keys, Quality.FINAL, values,
                                ["frame", "liver_surface_full", "export_volume"], lambda s, f: None)
        centre = np.asarray(out["frame"]["centre_mm"], float)
        s, v = out["liver_surface_full"], out["export_volume"]
        return FullResolution(Mesh((np.asarray(s["vertices_mm"], float) - centre) / 1000.0, s["triangles"]),
                              TetMesh(v["nodes"], v["tetrahedra"], v["surface_triangles"], v["surface_vertex_nodes"]))

    # -- helpers --------------------------------------------------------------------------------------------------
    def complete(self, values: ParamValues) -> ParamValues:
        """Preparation parameter values with defaults filled in (other modules' values are ignored)."""
        return {**self.pipeline.parameter_defaults(), **{k: v for k, v in values.items() if k.startswith("prepare.")}}


def assemble(ref: CaseRef, quality: Quality, out: dict) -> PreparedCase:
    """Step outputs -> PreparedCase, in liver-centred metres."""
    centre = np.asarray(out["frame"]["centre_mm"], float)

    def to_m(v_mm: np.ndarray) -> np.ndarray:
        return (np.asarray(v_mm, float) - centre) / 1000.0

    ls, lv, cont, sur, lm = (out[k] for k in ("liver_surface", "liver_volume", "container", "surroundings",
                                               "landmarks"))
    anatomy = {n: Mesh(to_m(m.vertices_mm), m.triangles) for n, m in out["anatomy"].items()}
    landmarks = {"bed": to_m(lm["bed_mm"])}
    provenance = {k: Provenance.MEASURED for k in ("liver", "anatomy", "labels", "container", "support_regions",
                                                    "contents_density", "gas_space", "bed", "leak_map")}
    if lm["umbilicus_mm"] is not None:
        landmarks["umbilicus"] = to_m(lm["umbilicus_mm"])
        provenance["umbilicus"] = Provenance.MEASURED
    else:
        provenance["umbilicus"] = Provenance.UNAVAILABLE
    return PreparedCase(
        ref=ref, quality=quality, centre=centre,
        liver_surface=Mesh(to_m(ls["vertices_mm"]), ls["triangles"]),
        liver_volume=TetMesh(lv["nodes"], lv["tetrahedra"], lv["surface_triangles"], lv["surface_vertex_nodes"]),
        labels=SurfaceLabels(out["labels"]["classes"], CONTACT_NAMES),
        support_regions=out["regions"]["support"],
        anatomy=anatomy,
        colours={"liver": LIVER_COLOUR, **{n: m.colour for n, m in out["anatomy"].items()}},
        opacities={"liver": 1.0, **{n: m.opacity for n, m in out["anatomy"].items()}},
        container=Mesh(to_m(cont["vertices_mm"]), cont["triangles"]),
        container_owner=cont["owner"], container_owner_names=tuple(cont["owner_names"]),
        contents_density=sur.density, gas_points=to_m(sur.gas_points_mm), gas_point_volume=sur.gas_point_ml * 1e-6,
        landmarks=landmarks,
        leak_map=LeakMap(out["leak_map"]["distance"], out["leak_map"]["world_to_voxel"]),
        provenance=provenance,
    )
