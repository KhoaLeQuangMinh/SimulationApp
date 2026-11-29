"""PatientPosition: gravity from the table angles (docs/MODEL.md, section 3)."""
from __future__ import annotations

import numpy as np

from simapp.domain.gravity import G, gravity_direction
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.engine.state import OverlaySpec, SimState

M = "position"


class PatientPosition:
    name = M

    def parameters(self) -> list[Parameter]:
        return [
            Parameter(M, "head_up", "Head-up tilt", 0.0, ParamKind.LIVE, unit="deg", minimum=-30.0, maximum=45.0,
                      help="reverse Trendelenburg; surgery is typically 15-30"),
            Parameter(M, "left_down", "Left-side-down tilt", 0.0, ParamKind.LIVE, unit="deg", minimum=-30.0,
                      maximum=30.0),
            Parameter(M, "gravity", "Gravity", G, ParamKind.LIVE, unit="m/s2", minimum=0.0, maximum=G),
        ]

    @staticmethod
    def direction(values: ParamValues) -> np.ndarray:
        return gravity_direction(values[f"{M}.head_up"], values[f"{M}.left_down"])

    def before_step(self, ctx: StepContext) -> None:
        g_dir = self.direction(ctx.values)
        ctx.backend.set_gravity(ctx.values[f"{M}.gravity"] * ctx.ramp * g_dir)
        ctx.shared["up"] = -g_dir

    def overlays(self, state: SimState, case: PreparedCase, values: ParamValues) -> list[OverlaySpec]:
        return [OverlaySpec("arrow", "gravity", {"direction": self.direction(values)})]
