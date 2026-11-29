"""The Simulator against a fake backend: module order, ramped gravity, surface forces, validity, instability."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.engine.modules.registry import default_modules
from simapp.engine.presets import PRESETS
from simapp.engine.simulator import InvalidScenario, Simulator, Unstable


class FakeBackend:
    def __init__(self):
        self.calls, self.gravity, self.forces, self.explode = [], None, None, False

    def build(self, spec):
        self.spec = spec
        self.calls.append("build")
        self.x = spec.body.mesh.nodes.copy()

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

    def set_spring_group(self, name, nodes, stiffness): ...

    def set_material(self, young, poisson):
        self.calls.append(("material", young, poisson))

    def reset(self): ...


class FixedCases:
    def __init__(self, case):
        self.case = case

    def prepare(self, ref, quality, values, progress=None):
        return self.case


@pytest.fixture
def sim(prepared):
    s = Simulator(FakeBackend(), FixedCases(prepared), default_modules())
    s.load(prepared.ref, prepared.quality)
    return s


def test_ivc_pins_preset_builds_fixed_nodes_and_keeps_contact_points_clear(sim, prepared):
    sim.build(PRESETS["supine-check-pins"].values)
    spec = sim.backend.spec
    assert [f.name for f in spec.fixed] == ["ivc_pins"] and len(spec.fixed[0].nodes) > 0
    fixed = prepared.liver_volume.nodes[spec.fixed[0].nodes]
    d = np.linalg.norm(spec.contact.points[:, None] - fixed[None], axis=2).min(1)
    assert d.min() >= sim.values["collision.keep_clear"]                    # never a contact point on a fixed node
    assert spec.surface_forces


def test_gravity_is_ramped_and_contents_push_up(sim):
    sim.build({**PRESETS["supine-check-pins"].values, "solver.ramp_time": 1.0, "solver.dt": 0.25})
    sim.step()
    assert np.allclose(sim.backend.gravity, [0, -9.81 * 0.25, 0])
    assert sim.backend.forces.sum(0)[1] > 0                                 # buoyancy points up (front)
    assert 0.8 < sim.state().metrics["buoyancy"].value < 1.0                # ~ rho_contents / rho_liver


def test_live_material_change_reinitialises(sim):
    sim.build(PRESETS["supine-check-pins"].values)
    sim.set_values({"material.young": 8000.0})
    sim.step()
    assert ("material", 8000.0, 0.45) in sim.backend.calls


def test_nothing_attaching_the_liver_blocks_the_run(sim):
    values = {**PRESETS["supine-pins-no-collision"].values, "support.ivc_pins.enabled": False}
    with pytest.raises(InvalidScenario, match="Nothing attaches the liver"):
        sim.build(values)


def test_unstable_simulation_is_reported(sim):
    sim.build(PRESETS["supine-check-pins"].values)
    sim.backend.explode = True
    with pytest.raises(Unstable):
        sim.step()


def test_m3_support_kinds_say_so_until_built(sim):
    with pytest.raises(NotImplementedError, match="M3"):
        sim.build({"support.ivc.enabled": True})


def test_finite_but_implausible_motion_is_caught(sim):
    sim.build(PRESETS["supine-check-pins"].values)
    rest_surface = sim.state().surface_positions.copy()
    sim.backend.step = lambda dt: sim.backend.x.__setitem__(0, sim.backend.x[0] + [0, 0, 1.2])   # 1.2 m, finite
    with pytest.raises(Unstable, match="moved 1200 mm"):
        sim.step()
    assert sim.unstable
    assert np.allclose(sim.state().surface_positions, rest_surface)        # the last good shape is kept


def test_implausible_speed_is_caught():
    from simapp.engine.simulator import implausible
    x = np.zeros((3, 3))
    assert implausible(x, x, 5.0, 0.3, 2.0).startswith("a point moved at 5.00 m/s")
    assert implausible(x, x, 0.1, 0.3, 2.0) is None
