"""Parameter declarations: every adjustable number is declared once, by the module that owns it.

The window builds its controls from these declarations, and presets, saved configs and the command line refer to
parameters by key, so a setting can never be defined in two places.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

ParamValue = float | int | bool | str


class ParamKind(Enum):
    """What happens when the parameter changes."""

    LIVE = "live"          # applied at the next simulation step, without stopping
    RESTART = "restart"    # the physics is rebuilt from the prepared case and returns to the CT shape
    PREPARE = "prepare"    # a case-preparation step re-runs (cached), then a restart


@dataclass(frozen=True)
class Parameter:
    """One adjustable setting. Values are stored in SI units; `display_unit` and `display_scale` are for the window."""

    module: str                        # owning module, e.g. "co2"
    name: str                          # e.g. "gas_ml"
    label: str                         # shown in the window, e.g. "Gas volume"
    default: ParamValue
    kind: ParamKind
    unit: str = ""                     # SI unit of the stored value, e.g. "m3", "Pa", "N/m", "deg"
    display_unit: str = ""             # e.g. "ml", "kPa"
    display_scale: float = 1.0         # shown value = stored value * display_scale
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    source: str = ""                   # where the default comes from (paper, measurement, derivation)
    help: str = ""

    @property
    def key(self) -> str:
        return f"{self.module}.{self.name}"


# Values for a set of parameters, keyed by Parameter.key ("module.name").
ParamValues = dict[str, ParamValue]
