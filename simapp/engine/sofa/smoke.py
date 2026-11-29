"""A tiny SOFA scene (a cube hanging under gravity) to check that SOFA works. Used by `simapp check-sofa`,
scripts/check_environment.py and the tests."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from simapp.engine.sofa.environment import add_sofa_to_path

GRID = (4, 4, 4)       # nodes per axis
SIZE = 0.05            # cube edge, m
DT = 0.02              # s
PLUGINS = ["Sofa.Component.ODESolver.Backward", "Sofa.Component.LinearSolver.Direct", "Sofa.Component.StateContainer",
           "Sofa.Component.Mass", "Sofa.Component.SolidMechanics.FEM.Elastic", "Sofa.Component.Topology.Container.Grid",
           "Sofa.Component.Constraint.Projective", "Sofa.Component.AnimationLoop", "Sofa.Component.LinearSystem"]


class HangingCube:
    """A soft cube fixed at its top face, sagging under gravity (z down)."""

    def __init__(self):
        add_sofa_to_path()
        import Sofa
        import Sofa.Simulation
        self._sim = Sofa.Simulation
        self.root = Sofa.Core.Node("root")
        self.root.addObject("RequiredPlugin", pluginName=PLUGINS)
        self.root.gravity = [0, 0, -9.81]
        self.root.dt = DT
        self.root.addObject("DefaultAnimationLoop")
        cube = self.root.addChild("cube")
        cube.addObject("EulerImplicitSolver", rayleighMass=0.1, rayleighStiffness=0.1)
        cube.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
        cube.addObject("RegularGridTopology", n=list(GRID), min=[0, 0, 0], max=[SIZE] * 3)
        self.mo = cube.addObject("MechanicalObject", template="Vec3d")
        cube.addObject("UniformMass", totalMass=0.13)
        cube.addObject("HexahedronFEMForceField", youngModulus=5000, poissonRatio=0.45)
        nx, ny, nz = GRID
        top = [i + nx * (j + ny * (nz - 1)) for j in range(ny) for i in range(nx)]   # x fastest, then y, then z
        cube.addObject("FixedProjectiveConstraint", indices=top)
        Sofa.Simulation.init(self.root)
        self.rest = self.positions()

    def positions(self) -> np.ndarray:
        return np.array(self.mo.position.value)

    def step(self) -> None:
        self._sim.animate(self.root, DT)


@dataclass(frozen=True)
class SmokeResult:
    steps: int
    finite: bool
    max_displacement_mm: float
    ms_per_step: float

    @property
    def ok(self) -> bool:
        return self.finite and self.max_displacement_mm > 0


def run(steps: int = 60) -> SmokeResult:
    cube = HangingCube()
    t = time.perf_counter()
    for _ in range(steps):
        cube.step()
    elapsed = time.perf_counter() - t
    x = cube.positions()
    return SmokeResult(steps, bool(np.isfinite(x).all()),
                       float(np.linalg.norm(x - cube.rest, axis=1).max() * 1000), elapsed / steps * 1000)
