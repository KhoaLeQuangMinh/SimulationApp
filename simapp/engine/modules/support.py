"""RegionSupport: everything that holds the liver at places on its surface, as one list of support regions
(docs/PLAN.md, section 6.7). Regions come from the case (found on the CT) and, later, from the support editor. Each
region behaves according to its kind, never its source (support_kinds.py).

The stiffness of the automatic regions are physics parameters declared here (docs/MODEL.md, section 7); a drawn
region carries its own. Switching regions on and off: "support.<region>.enabled" (presets set these); without it the
region's own default applies (the anatomical regions are on, "ivc_pins" is off). Spring and ligament regions can be
switched live; fixed and soft-contact regions need a restart (they change the scene).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.support import SupportKind, SupportRegion
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.engine.modules.support_kinds import BEHAVIOURS, Group, apply
from simapp.engine.state import Metric, SimState
from simapp.ports.backend import SceneSpec

M = "support"
AUTOMATIC = ("ivc_pins", "ivc", "bare_area", "right_triangular", "left_triangular", "hepatoduodenal", "stomach",
             "kidney_fat")
SCALED = {"ivc", "bare_area", "right_triangular", "left_triangular", "hepatoduodenal"}   # by support.scale
BUILT_ALWAYS = (SupportKind.SPRING, SupportKind.LIGAMENT)        # built even when off, so they can be switched live
SWITCHED_BY_RESTART = (SupportKind.FIXED, SupportKind.SOFT_CONTACT)   # they change the scene when switched


def enabled_key(region_name: str) -> str:
    return f"{M}.{region_name}.enabled"


def region_enabled(region: SupportRegion, values: ParamValues) -> bool:
    return bool(values.get(enabled_key(region.name), region.enabled))


def enabled_regions(case: PreparedCase, values: ParamValues) -> list[SupportRegion]:
    return [r for r in case.support_regions.regions if region_enabled(r, values)]


def _p(name, label, default, kind=ParamKind.LIVE, **kw) -> Parameter:
    return Parameter(M, name, label, default, kind, **kw)


def total_stiffness(region: SupportRegion, values: ParamValues) -> float:
    """Total stiffness of a region, N/m: from the parameters for the automatic regions, else the region's own."""
    n, v = region.name, values
    if n in ("ivc", "right_triangular", "left_triangular", "hepatoduodenal"):
        k = v[f"{M}.{n}.stiffness"]
    elif n == "bare_area":
        k = v[f"{M}.bare_area.tissue_E"] / v[f"{M}.bare_area.thickness"] * region.patch.area
    elif n == "stomach":
        k = v[f"{M}.stomach.tissue_E"] / v[f"{M}.stomach.depth"] * region.patch.area
    elif n == "kidney_fat":
        k = v[f"{M}.kidney_fat.tissue_E"] / v[f"{M}.kidney_fat.thickness"] * region.patch.area
    elif region.stiffness is not None:
        k = region.stiffness
    else:
        k = (region.stiffness_per_area or 0.0) * region.patch.area
    return k * (v[f"{M}.scale"] if n in SCALED else 1.0)


class RegionSupport:
    name = M

    def __init__(self):
        self._built: list[tuple[SupportRegion, list[Group]]] = []
        self._loads: dict[str, float] = {}

    def parameters(self) -> list[Parameter]:
        pa = dict(unit="Pa", display_unit="kPa", display_scale=1e-3)
        mm = dict(unit="m", display_unit="mm", display_scale=1e3)
        nm = dict(unit="N/m", minimum=10.0, maximum=50000.0)
        return [*(_p(f"{n}.enabled", n.replace("_", " "), n != "ivc_pins",
                     help="fixed and soft-contact regions need a restart") for n in AUTOMATIC),
                _p("scale", "Scale all ligament and attachment stiffness", 1.0, minimum=0.1, maximum=10.0,
                   help="no human measurements exist; vary to test sensitivity"),
                _p("ivc.stiffness", "IVC + hepatic veins", 5000.0, source="~E*A/L of three short wide veins", **nm),
                _p("bare_area.tissue_E", "Bare area: tissue stiffness", 2500.0, source="loose connective tissue",
                   minimum=500.0, maximum=20000.0, **pa),
                _p("bare_area.thickness", "Bare area: layer thickness", 0.0015, minimum=0.0005, maximum=0.005, **mm),
                _p("right_triangular.stiffness", "Right triangular ligament", 450.0,
                   source="peritoneal fold; liver capsule tensile data", **nm),
                _p("left_triangular.stiffness", "Left triangular ligament", 450.0, **nm),
                _p("hepatoduodenal.stiffness", "Hepatoduodenal ligament", 500.0, source="estimate", **nm),
                _p("stomach.tissue_E", "Stomach: stiffness", 1250.0, source="human cadaver indentation",
                   minimum=500.0, maximum=5000.0, **pa),
                _p("stomach.depth", "Stomach: depth", 0.05, minimum=0.01, maximum=0.1, **mm),
                _p("kidney_fat.tissue_E", "Kidney fat: stiffness", 2500.0, source="MRE shear 0.75-0.92 kPa",
                   minimum=500.0, maximum=10000.0, **pa),
                _p("kidney_fat.thickness", "Kidney fat: thickness", 0.015, minimum=0.002, maximum=0.03, **mm)]

    def requires(self, values: ParamValues) -> set[str]:
        return {"support_regions"}

    def kind_of(self, key: str, case: PreparedCase | None) -> ParamKind | None:
        """Switching a fixed or soft-contact region on or off changes the scene, so it needs a restart (the
        declaration says LIVE, which holds for springs and ligaments)."""
        if case is None or not (key.startswith(f"{M}.") and key.endswith(".enabled")):
            return None
        name = key[len(M) + 1:-len(".enabled")]
        region = next((r for r in case.support_regions.regions if r.name == name), None)
        return ParamKind.RESTART if region is not None and region.kind in SWITCHED_BY_RESTART else None

    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        self._built = []
        for r in case.support_regions.regions:
            if region_enabled(r, values) or r.kind in BUILT_ALWAYS:
                groups = BEHAVIOURS[r.kind].contribute(r, scene, case, total_stiffness(r, values))
                self._built.append((r, groups))

    def before_step(self, ctx: StepContext) -> None:
        self._loads = {}
        for r, groups in self._built:
            if not groups:
                continue
            total = total_stiffness(r, ctx.values)
            on = region_enabled(r, ctx.values)
            apply(groups, BEHAVIOURS[r.kind], total, on, ctx)
            if on:      # net spring force the region carries (N): sum of stiffness x displacement, active nodes
                force = np.zeros(3)
                for g in groups:
                    nodes = BEHAVIOURS[r.kind].active(g, ctx)
                    force += total * g.share * (ctx.positions[nodes] - ctx.rest_positions[nodes]).sum(0)
                self._loads[r.name] = float(np.linalg.norm(force))

    def metrics(self, state: SimState, case: PreparedCase, values: ParamValues) -> dict[str, Metric]:
        return {f"load.{n}": Metric(f, "N", f"Load on {n.replace('_', ' ')}") for n, f in self._loads.items()}

    def with_settings(self, region: SupportRegion, values: ParamValues) -> SupportRegion:
        """The region with its effective stiffness filled in (for display and export)."""
        return replace(region, stiffness=total_stiffness(region, values))

    @staticmethod
    def holds_the_liver(case: PreparedCase, values: ParamValues) -> bool:
        """True if an enabled region can hold the liver up on its own (used by the validity rules)."""
        return any(r.kind in (SupportKind.FIXED, SupportKind.SPRING, SupportKind.LIGAMENT)
                   for r in enabled_regions(case, values))
