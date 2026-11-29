"""Pure physics maths: gravity, gas level, hydrostatic support (Archimedes), measurements."""
from __future__ import annotations

import numpy as np
import pyvista as pv

from simapp.domain.gas import gas_level
from simapp.domain.gravity import G, gravity_direction, ramp
from simapp.domain.hydrostatic import hydrostatic_forces, outward, top_level
from simapp.domain.metrics import displacement, leak_fraction
from simapp.domain.types import LeakMap


def sphere(radius=0.05):
    s = pv.Sphere(radius=radius, theta_resolution=60, phi_resolution=60).triangulate().clean()
    return np.asarray(s.points, float), s.faces.reshape(-1, 4)[:, 1:]


def test_gravity_directions():
    assert np.allclose(gravity_direction(0, 0), [0, -1, 0])                 # supine: to the back
    assert np.allclose(gravity_direction(90, 0), [0, 0, -1])                # standing: to the feet
    assert np.allclose(gravity_direction(0, 90), [-1, 0, 0])                # on the left side: to the left
    assert np.isclose(np.linalg.norm(gravity_direction(20, 10)), 1)
    assert ramp(0.5, 1.0) == 0.5 and ramp(2.0, 1.0) == 1.0 and ramp(0.1, 0.0) == 1.0


def test_gas_level_puts_the_volume_above_it():
    pts = np.random.default_rng(0).uniform(-1, 1, (20000, 3))
    level = gas_level(pts, point_volume=1.0, up=np.array([0, 1.0, 0]), gas_volume=5000)
    assert np.isclose((pts[:, 1] > level).sum(), 5000, atol=2)


def test_fully_wet_sphere_gets_archimedes_buoyancy():
    v, f = sphere()
    f = outward(v, f)
    up, rho = np.array([0, 1.0, 0]), 1000.0
    forces, dry = hydrostatic_forces(v, f, rho, up, top_level(v, up))
    volume = 4 / 3 * np.pi * 0.05 ** 3
    assert not dry.any()
    assert np.isclose(forces.sum(0) @ up, rho * G * volume, rtol=0.01)
    assert np.allclose(forces.sum(0)[[0, 2]], 0, atol=1e-3)


def test_gas_above_the_middle_removes_part_of_the_support():
    v, f = sphere()
    f = outward(v, f)
    up = np.array([0, 1.0, 0])
    wet, _ = hydrostatic_forces(v, f, 1000.0, up, top_level(v, up))
    half, dry = hydrostatic_forces(v, f, 1000.0, up, 0.0)                     # gas down to the sphere's centre
    assert 0.3 < dry.mean() < 0.7
    assert 0 < half.sum(0) @ up < wet.sum(0) @ up


def test_displacement_and_leak():
    rest = np.zeros((4, 3))
    moved = rest + [[0, 0.001, 0], [0, 0.002, 0], [0, 0.003, 0], [0, 0.010, 0]]
    d = displacement(moved, rest)
    assert np.isclose(d.max, 0.010) and np.isclose(d.mean, 0.004)
    lm = LeakMap(np.array([[[0.0, 0.005]]]), np.eye(4))                     # voxel (0,0,1) is 5 mm outside
    pts = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1.2]], float)
    assert np.isclose(leak_fraction(pts, lm), 2 / 3)
    assert np.isclose(leak_fraction(pts, lm, exclude=np.array([False, True, False])), 1 / 3)
