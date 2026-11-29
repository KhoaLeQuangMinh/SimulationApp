"""RegionSupport: everything that holds the liver at places on its surface, as one list of support regions
(docs/PLAN.md, section 6.7). Regions come from the case (found on the CT) and, later, from the support editor. Each
region behaves according to its kind, never its source (support_kinds.py).

Switching a region on or off: the value "support.<region>.enabled" (presets set these); without it, the region's own
default applies (the automatic anatomical regions are on, "ivc_pins" is off).
"""
from __future__ import annotations

from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.support import SupportKind, SupportRegion
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.engine.modules.support_kinds import BEHAVIOURS
from simapp.ports.backend import SceneSpec

M = "support"
AUTOMATIC = ("ivc_pins", "ivc", "bare_area", "right_triangular", "left_triangular", "hepatoduodenal", "stomach",
             "kidney_fat")


def enabled_key(region_name: str) -> str:
    return f"{M}.{region_name}.enabled"


def region_enabled(region: SupportRegion, values: ParamValues) -> bool:
    return bool(values.get(enabled_key(region.name), region.enabled))


def enabled_regions(case: PreparedCase, values: ParamValues) -> list[SupportRegion]:
    return [r for r in case.support_regions.regions if region_enabled(r, values)]


class RegionSupport:
    name = M

    def __init__(self):
        self._active: list[SupportRegion] = []

    def parameters(self) -> list[Parameter]:
        return [Parameter(M, f"{n}.enabled", n.replace("_", " "), n != "ivc_pins", ParamKind.LIVE,
                          help="restart needed for fixed and soft-contact regions") for n in AUTOMATIC]

    def requires(self, values: ParamValues) -> set[str]:
        return {"support_regions"}

    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        self._active = enabled_regions(case, values)
        for r in self._active:
            BEHAVIOURS[r.kind].contribute(r, scene, case, values)

    def before_step(self, ctx: StepContext) -> None:
        for r in self._active:
            BEHAVIOURS[r.kind].before_step(r, ctx)

    @staticmethod
    def holds_the_liver(case: PreparedCase, values: ParamValues) -> bool:
        """True if an enabled region can hold the liver up on its own (used by the validity rules)."""
        return any(r.kind in (SupportKind.FIXED, SupportKind.SPRING, SupportKind.LIGAMENT)
                   for r in enabled_regions(case, values))
