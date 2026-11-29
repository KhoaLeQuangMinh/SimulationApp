"""Validity rules, checked before Run (docs/PLAN.md, section 3.3). Each rule is one small object; a blocking problem
stops the run with an explanation instead of running a meaningless simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from simapp.domain.params import ParamValues
from simapp.domain.support import Provenance, SupportKind
from simapp.domain.types import PreparedCase
from simapp.engine.modules.support import RegionSupport, enabled_regions


@dataclass(frozen=True)
class Problem:
    rule: str
    message: str
    blocking: bool = True


class Rule(Protocol):
    def check(self, case: PreparedCase, values: ParamValues, modules: list) -> Problem | None: ...


class NothingAttachesTheLiver:
    def check(self, case, values, modules):
        gravity_on = values.get("position.gravity", 0) > 0
        collision = values.get("collision.enabled", False)
        if gravity_on and not collision and not RegionSupport.holds_the_liver(case, values):
            return Problem("nothing-attaches", "Nothing attaches the liver and collision is off: it would fall. "
                                               "Switch on a support region (e.g. IVC pins) or collision.")
        return None


class SoftContactNeedsCollision:
    def check(self, case, values, modules):
        soft = [r.name for r in enabled_regions(case, values) if r.kind is SupportKind.SOFT_CONTACT]
        if soft and not values.get("collision.enabled", False):
            return Problem("soft-needs-collision", f"Soft contact regions ({', '.join(soft)}) only soften the "
                                                   "collision boundary: switch collision on, or the regions off.")
        return None


class RequiredPartsAvailable:
    def check(self, case, values, modules):
        missing = set()
        for m in modules:
            if hasattr(m, "requires"):
                missing |= {p for p in m.requires(values)
                            if case.provenance.get(p, Provenance.MEASURED) is Provenance.UNAVAILABLE}
        if missing:
            return Problem("missing-parts", f"This case has no {', '.join(sorted(missing))}; switch off the modules "
                                            "that need them.")
        return None


DEFAULT_RULES: tuple[Rule, ...] = (NothingAttachesTheLiver(), SoftContactNeedsCollision(), RequiredPartsAvailable())


def check(case: PreparedCase, values: ParamValues, modules: list,
          rules: tuple[Rule, ...] = DEFAULT_RULES) -> list[Problem]:
    return [p for r in rules if (p := r.check(case, values, modules)) is not None]
