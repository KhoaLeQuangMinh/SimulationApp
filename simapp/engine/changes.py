"""What a parameter change costs: applied live, a restart from the CT shape, or a new case preparation.

The window asks before a restart, and the session applies each change the right way; both use this one rule."""
from __future__ import annotations

from simapp.domain.params import ParamKind, ParamValues
from simapp.domain.types import PreparedCase
from simapp.engine.modules.base import KindOverride, ParameterProvider

PREPARE_PREFIX = "prepare."
_ORDER = {ParamKind.LIVE: 0, ParamKind.RESTART: 1, ParamKind.PREPARE: 2}


def kind_of(key: str, modules: list, case: PreparedCase | None) -> ParamKind:
    if key.startswith(PREPARE_PREFIX):
        return ParamKind.PREPARE
    for m in modules:
        if isinstance(m, KindOverride):
            k = m.kind_of(key, case)
            if k is not None:
                return k
    for m in modules:
        if isinstance(m, ParameterProvider):
            for p in m.parameters():
                if p.key == key:
                    return p.kind
    return ParamKind.RESTART                       # an unknown key: the safe choice


def kind_of_changes(changes: ParamValues, modules: list, case: PreparedCase | None) -> ParamKind:
    """The most expensive kind among the changes (LIVE if there are none)."""
    kinds = [kind_of(k, modules, case) for k in changes]
    return max(kinds, key=_ORDER.__getitem__, default=ParamKind.LIVE)
