"""Co2: pneumoperitoneum (docs/MODEL.md, section 6). The gas collects at the top of the abdomen (against gravity) and
displaces the mobile contents; the liver surface above the gas level loses their support. This module only finds the
level and shares it (StepContext.shared["gas_level"]); Surroundings turns it into forces."""
from __future__ import annotations

import numpy as np

from simapp.domain.gas import gas_level
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import StepContext
from simapp.engine.state import OverlaySpec, SimState

M = "co2"


class Co2:
    name = M

    def __init__(self):
        self._key = None
        self._level: float | None = None
        self._up = np.array([0.0, 1.0, 0.0])

    def parameters(self) -> list[Parameter]:
        return [
            Parameter(M, "enabled", "CO2 pneumoperitoneum", False, ParamKind.LIVE),
            Parameter(M, "gas_volume", "Gas inside the original abdominal space", 1.5e-3, ParamKind.LIVE, unit="m3",
                      display_unit="ml", display_scale=1e6, minimum=0.0, maximum=4e-3,
                      help="the rest of the insufflated gas sits in the space made by the lifted wall (not simulated)"),
        ]

    def requires(self, values: ParamValues) -> set[str]:
        return {"gas_space"} if values[f"{M}.enabled"] else set()

    def level(self, case: PreparedCase, up: np.ndarray, volume: float) -> float:
        key = (tuple(np.round(up, 9)), volume)
        if key != self._key:                          # the level only changes with the tilt or the gas volume
            self._key, self._level = key, gas_level(case.gas_points, case.gas_point_volume, up, volume)
        return self._level

    def before_step(self, ctx: StepContext) -> None:
        if not ctx.values[f"{M}.enabled"] or ctx.values[f"{M}.gas_volume"] <= 0:
            self._level, self._key = None, None       # no gas: the whole liver surface stays wet
            return
        self._up = ctx.shared["up"]
        ctx.shared["gas_level"] = self.level(ctx.case, self._up, ctx.values[f"{M}.gas_volume"])

    def overlays(self, state: SimState, case: PreparedCase, values: ParamValues) -> list[OverlaySpec]:
        if not values[f"{M}.enabled"] or self._level is None:
            return []
        up, level = self._up, self._level
        gas = case.gas_points[case.gas_points @ up > level]
        out = [OverlaySpec("plane", "gas level", {"normal": up, "point": up * level}),
               OverlaySpec("points", "gas region", {"points": gas[:: max(1, len(gas) // 20000)]})]
        if "umbilicus" in case.landmarks:
            out.append(OverlaySpec("marker", "port (umbilicus)", {"point": case.landmarks["umbilicus"]}))
        return out
