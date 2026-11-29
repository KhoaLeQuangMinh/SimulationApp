"""LiverMaterial: the liver as a tetrahedral elastic body (docs/MODEL.md, section 2)."""
from __future__ import annotations

from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.ports.backend import ElasticBody, SceneSpec

M = "material"


class LiverMaterial:
    name = M

    def __init__(self):
        self._applied: tuple[float, float] | None = None

    def parameters(self) -> list[Parameter]:
        return [
            Parameter(M, "young", "Young's modulus", 5000.0, ParamKind.LIVE, unit="Pa", display_unit="kPa",
                      display_scale=1e-3, minimum=1000.0, maximum=20000.0,
                      source="in-vivo liver ~2-10 kPa (elastography)"),
            Parameter(M, "poisson", "Poisson ratio", 0.45, ParamKind.LIVE, minimum=0.30, maximum=0.49,
                      source="common in liver models (0.45-0.49)"),
            Parameter(M, "density", "Density", 1060.0, ParamKind.RESTART, unit="kg/m3", minimum=1000.0,
                      maximum=1100.0, source="liver tissue"),
            Parameter(M, "formulation", "Formulation", "corotational", ParamKind.RESTART,
                      choices=("corotational", "linear"), help="corotational handles large rotations"),
        ]

    def requires(self, values: ParamValues) -> set[str]:
        return {"liver"}

    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        scene.body = ElasticBody(case.liver_volume, values[f"{M}.young"], values[f"{M}.poisson"],
                                 values[f"{M}.density"], values[f"{M}.formulation"])
        self._applied = (values[f"{M}.young"], values[f"{M}.poisson"])

    def before_step(self, ctx: StepContext) -> None:
        wanted = (ctx.values[f"{M}.young"], ctx.values[f"{M}.poisson"])
        if wanted != self._applied:                       # a LIVE change: re-initialise the elements
            ctx.backend.set_material(*wanted)
            self._applied = wanted
