"""The six small interfaces a physics module may implement (docs/PLAN.md, sections 3.1 and 3.3).

A module implements only those it needs (interface segregation): the liver material only declares parameters and
contributes the elastic body; CO2 has a step hook, overlays and metrics, but adds nothing to the scene itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import PreparedCase
from simapp.engine.state import Metric, OverlaySpec, SimState
from simapp.ports.backend import PhysicsBackend, SceneSpec


@dataclass
class StepContext:
    """Everything a step hook may read or set before one simulation step."""

    time: float                       # s
    dt: float                         # s
    ramp: float                       # 0..1, loads are ramped up over the first second(s)
    positions: np.ndarray             # (n, 3) volume nodes, m
    surface_positions: np.ndarray     # (k, 3) surface vertices, m
    rest_positions: np.ndarray        # (n, 3) the CT shape, m
    case: PreparedCase
    values: ParamValues
    backend: PhysicsBackend
    shared: dict[str, Any] = field(default_factory=dict)   # module-to-module data, e.g. "gas_level", "up"


@runtime_checkable
class ParameterProvider(Protocol):
    def parameters(self) -> list[Parameter]:
        """Declared once; the window builds controls from these."""
        ...


@runtime_checkable
class SceneContributor(Protocol):
    def contribute(self, scene: SceneSpec, case: PreparedCase, values: ParamValues) -> None:
        """Add backend-neutral pieces to the scene (an elastic body, a spring group, contact, ...)."""
        ...


@runtime_checkable
class StepHook(Protocol):
    def before_step(self, ctx: StepContext) -> None:
        """Called every step, e.g. update pressure forces, switch pull-only regions."""
        ...


@runtime_checkable
class OverlayProvider(Protocol):
    def overlays(self, state: SimState, case: PreparedCase, values: ParamValues) -> list[OverlaySpec]:
        """What to draw (not how)."""
        ...


@runtime_checkable
class MetricProvider(Protocol):
    def metrics(self, state: SimState, case: PreparedCase, values: ParamValues) -> dict[str, Metric]: ...


@runtime_checkable
class RequirementProvider(Protocol):
    def requires(self, values: ParamValues) -> set[str]:
        """Parts of the PreparedCase this module needs, e.g. {"container"} (see PreparedCase.provenance)."""
        ...


@runtime_checkable
class KindOverride(Protocol):
    def kind_of(self, key: str, case: PreparedCase | None) -> ParamKind | None:
        """The kind of one of this module's parameters for this case, when it differs from the declaration (switching
        a fixed support region changes the scene, so it needs a restart); None = as declared."""
        ...


@runtime_checkable
class SupportModel(ParameterProvider, SceneContributor, StepHook, OverlayProvider, MetricProvider,
                   RequirementProvider, Protocol):
    """Everything that holds the liver at places on its surface. One implementation: RegionSupport (M2/M3)."""
