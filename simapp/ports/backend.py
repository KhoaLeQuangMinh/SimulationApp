"""Port: how the engine runs physics. Modules describe the scene in a small, backend-neutral vocabulary (SceneSpec);
an adapter (engine/sofa/backend.py) turns it into a real solver. The backend knows nothing about livers, CO2 or
ligaments: only an elastic body, fixed nodes, spring groups, forces on surface points, gravity and contact."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from simapp.domain.types import Mesh, TetMesh


@dataclass(frozen=True)
class ElasticBody:
    mesh: TetMesh
    young: float                  # Pa
    poisson: float
    density: float                # kg/m3
    formulation: str = "corotational"     # or "linear"


@dataclass(frozen=True)
class FixedNodes:
    name: str
    nodes: np.ndarray             # node indices held still


@dataclass(frozen=True)
class SpringGroup:
    """Springs pulling nodes back to their rest (CT) positions. One stiffness for the whole group: SOFA is unstable
    with per-node stiffness. Pull-only / press-only behaviour is done by changing the node list each step."""

    name: str
    nodes: np.ndarray             # node indices currently in the group
    stiffness: float              # N/m per node


@dataclass(frozen=True)
class ContactSpec:
    """Frictionless contact between points on the body surface and a fixed obstacle surface."""

    points: np.ndarray            # (p, 3) contact points on the body surface at rest (never on fixed nodes)
    obstacle: Mesh
    alarm_distance: float         # m
    contact_distance: float       # m
    solver_iterations: int = 100
    solver_tolerance: float = 1e-6


@dataclass(frozen=True)
class SolverSpec:
    dt: float                     # s
    rayleigh_mass: float = 0.1
    rayleigh_stiffness: float = 0.1


@dataclass
class SceneSpec:
    """What to simulate, filled in by the modules (SceneContributor) before the backend builds it."""

    body: ElasticBody | None = None
    solver: SolverSpec | None = None
    fixed: list[FixedNodes] = field(default_factory=list)
    springs: list[SpringGroup] = field(default_factory=list)
    contact: ContactSpec | None = None
    surface_forces: bool = False  # a force target on the body surface (contents pressure)
    obstacle_removed: list[np.ndarray] = field(default_factory=list)   # obstacle triangles taken out (soft contacts)


@runtime_checkable
class PhysicsBackend(Protocol):
    def build(self, spec: SceneSpec) -> None:
        """Create the simulation from the spec, at the rest (CT) shape."""
        ...

    def step(self, dt: float) -> None: ...

    def positions(self) -> np.ndarray:
        """(n, 3) volume node positions, m."""
        ...

    def surface_positions(self) -> np.ndarray:
        """(k, 3) surface vertex positions, m."""
        ...

    def velocities(self) -> np.ndarray:
        """(n, 3) volume node velocities, m/s."""
        ...

    def set_gravity(self, g: np.ndarray) -> None: ...

    def set_surface_forces(self, forces: np.ndarray) -> None:
        """(k, 3) forces on the surface vertices, N."""
        ...

    def set_spring_group(self, name: str, nodes: np.ndarray, stiffness: float) -> None:
        """Replace a group's node list and stiffness (one stiffness per group)."""
        ...

    def set_material(self, young: float, poisson: float) -> None:
        """Change the body's material; re-initialises the elements."""
        ...

    def reset(self) -> None:
        """Back to the rest (CT) shape, same scene."""
        ...
