"""Test doubles for the engine's ports."""
from __future__ import annotations

import numpy as np


class FakeBackend:
    """Records what the engine asks for; positions only change when a test moves them."""

    def __init__(self):
        self.calls, self.gravity, self.forces, self.explode = [], None, None, False
        self.springs: dict[str, tuple[np.ndarray, float]] = {}

    def build(self, spec):
        self.spec = spec
        self.calls.append("build")
        self.x = spec.body.mesh.nodes.copy()
        self.springs = {g.name: (g.nodes, g.stiffness) for g in spec.springs}

    def step(self, dt):
        self.calls.append("step")
        if self.explode:
            self.x[0] = np.nan

    def positions(self):
        return self.x.copy()

    def surface_positions(self):
        return self.x[self.spec.body.mesh.surface_vertex_nodes]

    def velocities(self):
        return np.zeros_like(self.x)

    def set_gravity(self, g):
        self.gravity = np.asarray(g)

    def set_surface_forces(self, f):
        self.forces = np.asarray(f)

    def set_spring_group(self, name, nodes, stiffness):
        self.springs[name] = (np.asarray(nodes), stiffness)

    def set_material(self, young, poisson):
        self.calls.append(("material", young, poisson))

    def reset(self): ...


class FixedCases:
    def __init__(self, case):
        self.case = case

    def prepare(self, ref, quality, values, progress=None):
        return self.case
