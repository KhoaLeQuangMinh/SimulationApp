"""Named scenarios: each is a set of parameter values (docs/PLAN.md, section 1, acceptance table).

Presets that reproduce earlier runs fix the time step and duration those runs used and don't stop early when settled.
A preset with a `reference` is reported as its difference from that preset's result: the CT already shows the liver
under supine gravity, so position and CO2 scenarios are compared with the supine run of the same model (for the
surgical stages: the intact one, because the CT was taken before anything was cut).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from simapp.domain.params import ParamValues
from simapp.engine.modules.support import AUTOMATIC, enabled_key


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    values: ParamValues = field(default_factory=dict)
    reference: str | None = None


def _only(*regions: str) -> ParamValues:
    """Switch on exactly these support regions."""
    return {enabled_key(n): n in regions for n in AUTOMATIC}


_REPRODUCE = {"solver.stop_when_settled": False, "solver.dt": 0.05, "solver.max_time": 4.0}
_PINS = _only("ivc_pins")
_ANATOMICAL = _only(*(n for n in AUTOMATIC if n != "ivc_pins"))                  # stage 1
_SURGERY = {"position.head_up": 20.0, "position.left_down": 10.0, "co2.enabled": True, "co2.gas_volume": 1.5e-3}


def _scale(x: float) -> ParamValues:
    return {"support.scale": x}


_LIST = [
    # -- the first runs (IVC pins) --------------------------------------------------------------------------------
    Preset("supine-pins-no-collision", "Supine gravity applied again; IVC pins only, no collision, no support from the "
                                       "contents (the first run: the liver falls freely around its pins)",
           {**_REPRODUCE, **_PINS, "collision.enabled": False, "surroundings.enabled": False, "solver.dt": 0.01,
            "solver.max_time": 3.0}),
    Preset("supine-pins-no-support-800", "Supine; IVC pins and collision with 800 contact points, but no support from "
                                         "the contents (the liver sinks into fat that is modelled as empty)",
           {**_REPRODUCE, **_PINS, "surroundings.enabled": False, "collision.points_final": 800}),
    Preset("supine-check-pins", "Supine check with IVC pins: collision and support from the contents (should barely "
                                "move)", {**_REPRODUCE, **_PINS}),
    Preset("tilt-pins", "Head-up 20°, left-down 10°, no CO2; IVC pins", {**_REPRODUCE, **_PINS,
           "position.head_up": 20.0, "position.left_down": 10.0}, reference="supine-check-pins"),
    Preset("co2-flat-pins", "CO2 1.5 L lying flat; IVC pins", {**_REPRODUCE, **_PINS, "co2.enabled": True,
           "co2.gas_volume": 1.5e-3}, reference="supine-check-pins"),
    *(Preset(f"surgery-pins-{ml}ml", f"Surgery: head-up 20°, left-down 10°, CO2 {ml / 1000:g} L; IVC pins",
             {**_REPRODUCE, **_PINS, **_SURGERY, "co2.gas_volume": ml * 1e-6}, reference="supine-check-pins")
      for ml in (750, 1500, 3000)),
    # -- anatomical supports (stage 1 = all regions on, falciform cut) ---------------------------------------------
    Preset("supine-check", "Supine check with the anatomical supports (stage 1)", {**_REPRODUCE, **_ANATOMICAL}),
    Preset("surgery-stage1", "Surgery, stage 1 (all ligaments intact, falciform cut): head-up 20°, left-down 10°, "
                             "CO2 1.5 L", {**_REPRODUCE, **_ANATOMICAL, **_SURGERY}, reference="supine-check"),
    Preset("surgery-stage2", "Surgery, stage 2: left lateral section mobilised (left triangular ligament cut)",
           {**_REPRODUCE, **_ANATOMICAL, **_SURGERY, enabled_key("left_triangular"): False},
           reference="supine-check"),
    Preset("surgery-stage3", "Surgery, stage 3: right liver mobilised (right triangular ligament and bare area cut)",
           {**_REPRODUCE, **_ANATOMICAL, **_SURGERY, enabled_key("right_triangular"): False,
            enabled_key("bare_area"): False}, reference="supine-check"),
    # -- sensitivity to the (unmeasured) ligament stiffness ---------------------------------------------------------
    *(Preset(f"supine-check-lig-x{x:g}", f"Supine check, ligament stiffness x{x:g}",
             {**_REPRODUCE, **_ANATOMICAL, **_scale(x)}) for x in (0.333, 3)),
    *(Preset(f"surgery-stage1-lig-x{x:g}", f"Surgery stage 1, ligament stiffness x{x:g}",
             {**_REPRODUCE, **_ANATOMICAL, **_SURGERY, **_scale(x)}, reference=f"supine-check-lig-x{x:g}")
      for x in (0.333, 3)),
]
PRESETS = {p.name: p for p in _LIST}
