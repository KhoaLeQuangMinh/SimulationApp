"""SolverSettings: time stepping, load ramp and when to stop (docs/PLAN.md, section 6.2)."""
from __future__ import annotations

from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import PreparedCase
from simapp.ports.backend import SceneSpec, SolverSpec

M = "solver"


class SolverSettings:
    name = M

    def parameters(self) -> list[Parameter]:
        return [
            Parameter(M, "dt", "Time step", 0.05, ParamKind.RESTART, unit="s", minimum=0.005, maximum=0.1,
                      help="only the settled shape matters, so the step can be large"),
            Parameter(M, "ramp_time", "Load ramp", 1.0, ParamKind.LIVE, unit="s", minimum=0.0, maximum=3.0,
                      help="loads are applied gradually over this time"),
            Parameter(M, "rayleigh_mass", "Damping (mass)", 0.1, ParamKind.RESTART, minimum=0.0, maximum=1.0),
            Parameter(M, "rayleigh_stiffness", "Damping (stiffness)", 0.1, ParamKind.RESTART, minimum=0.0,
                      maximum=1.0),
            Parameter(M, "stop_when_settled", "Stop when settled", True, ParamKind.LIVE),
            Parameter(M, "settle_speed", "Settled below speed", 0.001, ParamKind.LIVE, unit="m/s",
                      display_unit="mm/s", display_scale=1e3, minimum=1e-4, maximum=1e-2),
            Parameter(M, "settle_hold", "Settled for", 0.5, ParamKind.LIVE, unit="s", minimum=0.1, maximum=3.0),
            Parameter(M, "settle_window_steps", "Settled window (steps)", 20, ParamKind.LIVE, minimum=0, maximum=200,
                      help="window in steps for surface-displacement stopping rule (0 falls back to speed rule)"),
            Parameter(M, "settle_tol", "Settled tolerance", 0.0005, ParamKind.LIVE, unit="m",
                      display_unit="mm", display_scale=1e3, minimum=1e-5, maximum=0.01,
                      help="largest surface vertex movement over the window to count as settled"),
            Parameter(M, "max_time", "Maximum time", 4.0, ParamKind.LIVE, unit="s", minimum=0.1, maximum=30.0),
            Parameter(M, "max_displacement", "Instability: largest plausible movement", 0.3, ParamKind.LIVE, unit="m",
                      display_unit="mm", display_scale=1e3, minimum=0.05, maximum=1.0,
                      help="stop if any point moves farther than this from its CT position (bigger than the abdomen)"),
            Parameter(M, "max_speed", "Instability: largest plausible speed", 2.0, ParamKind.LIVE, unit="m/s",
                      minimum=0.1, maximum=10.0,
                      help="stop if any point moves faster than this (real runs stay well under 1 m/s)"),
        ]

    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        scene.solver = SolverSpec(values[f"{M}.dt"], values[f"{M}.rayleigh_mass"], values[f"{M}.rayleigh_stiffness"])
