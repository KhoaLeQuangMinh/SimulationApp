"""Named scenarios: each is a set of parameter values (docs/PLAN.md, section 1, acceptance table). Presets that
reproduce earlier runs fix the time step and duration those runs used and don't stop early when settled."""
from __future__ import annotations

from dataclasses import dataclass, field

from simapp.domain.params import ParamValues
from simapp.engine.modules.support import AUTOMATIC, enabled_key


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    values: ParamValues = field(default_factory=dict)


def _only(*regions: str) -> ParamValues:
    """Switch on exactly these support regions."""
    return {enabled_key(n): n in regions for n in AUTOMATIC}


_REPRODUCE = {"solver.stop_when_settled": False}
_IVC_PINS = _only("ivc_pins")

PRESETS = {p.name: p for p in [
    Preset("supine-pins-no-collision", "Supine gravity applied again; IVC pins only, no collision, no support from the "
                                       "contents (the first run: the liver falls freely around its pins)",
           {**_REPRODUCE, **_IVC_PINS, "collision.enabled": False, "surroundings.enabled": False,
            "solver.dt": 0.01, "solver.max_time": 3.0}),
    Preset("supine-pins-no-support-800", "Supine; IVC pins and collision with 800 contact points, but no support from "
                                         "the contents (the liver sinks into fat that is modelled as empty)",
           {**_REPRODUCE, **_IVC_PINS, "surroundings.enabled": False, "collision.points_final": 800,
            "solver.dt": 0.05, "solver.max_time": 4.0}),
    Preset("supine-check-pins", "Supine check with IVC pins: collision and support from the contents (should barely "
                                "move)",
           {**_REPRODUCE, **_IVC_PINS, "solver.dt": 0.05, "solver.max_time": 4.0}),
]}
