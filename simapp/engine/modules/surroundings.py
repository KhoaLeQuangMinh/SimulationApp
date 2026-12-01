"""Surroundings: support from the mobile abdominal contents, treated as a fluid (docs/MODEL.md, section 5). Each step,
hydrostatic pressure on the wet liver surface is turned into forces on the surface nodes. CO2 (M3) sets the gas level
in StepContext.shared["gas_level"]; without gas the whole surface is wet."""
from __future__ import annotations

import numpy as np

from simapp.domain.geometry import signed_volume
from simapp.domain.gravity import G
from simapp.domain.hydrostatic import hydrostatic_forces, outward, top_level
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.engine.state import Metric, SimState
from simapp.ports.backend import SceneSpec

M = "surroundings"


class Surroundings:
    name = M

    def __init__(self):
        self._tri = None
        self._buoyancy = 0.0
        self._dry = 0.0

    def parameters(self) -> list[Parameter]:
        return [
            Parameter(M, "enabled", "Support from the surrounding contents", True, ParamKind.LIVE),
            Parameter(M, "density", "Contents density (0 = from the CT)", 0.0, ParamKind.LIVE, unit="kg/m3",
                      minimum=0.0, maximum=1100.0, source="1000 + HU, averaged over the mobile contents"),
        ]

    def requires(self, values: ParamValues) -> set[str]:
        return {"contents_density"} if values[f"{M}.enabled"] and not values[f"{M}.density"] else set()

    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        scene.surface_forces = True                     # always present, so the support can be switched on live
        s = case.liver_surface
        self._tri = outward(s.vertices, s.triangles)
        self._rest = s.vertices
        self._liver_mass = values["material.density"] * signed_volume(s.vertices, self._tri)

    def density(self, case: PreparedCase, values: ParamValues) -> float:
        return values[f"{M}.density"] or (case.contents_density or 1000.0)

    def before_step(self, ctx: StepContext) -> None:
        x = ctx.surface_positions
        if not ctx.values[f"{M}.enabled"]:
            ctx.backend.set_surface_forces(np.zeros_like(x))
            ctx.shared["dry"] = np.ones(len(x), bool)
            self._buoyancy = 0.0
            return
        up = ctx.shared["up"]
        h_top = ctx.shared.get("gas_level", top_level(self._rest, up))
        f, dry = hydrostatic_forces(x, self._tri, self.density(ctx.case, ctx.values), up, h_top, ctx.ramp)
        ctx.backend.set_surface_forces(f)
        ctx.shared["dry"] = dry
        self._dry = float(dry.mean())
        weight = self._liver_mass * G * ctx.ramp
        self._buoyancy = float(f.sum(0) @ up / weight) if weight > 0 else 0.0

    def metrics(self, state: SimState, case: PreparedCase, values: ParamValues) -> dict[str, Metric]:
        return {"buoyancy": Metric(self._buoyancy, "", "Weight carried by the contents"),
                "in_gas": Metric(self._dry, "", "Liver surface in gas")}
