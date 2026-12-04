"""PIVOTS's partial surfaces (domain/partial.py): its Perlin noise, random patch and noise model."""
from __future__ import annotations

import numpy as np
import pytest
import vtk

from simapp.domain.partial import (
    NoiseRanges,
    Surface,
    add_noise,
    covered_fraction,
    perlin,
    random_patch,
    submesh,
)
from tests.test_camera import sphere


@pytest.mark.parametrize("frequency, phase, amplitude", [((15, 15, 15), (12.3, 77.7, 140.1), 1.0),
                                                         ((70, 10, 40), (1, 500, 999), 0.01)])
def test_perlin_noise_is_vtks(frequency, phase, amplitude):
    pts = np.random.default_rng(0).uniform(-0.3, 0.3, (500, 3))
    n = vtk.vtkPerlinNoise()
    n.SetFrequency(*frequency)
    n.SetPhase(*phase)
    n.SetAmplitude(amplitude)
    assert np.allclose(perlin(pts, frequency, phase, amplitude), [n.EvaluateFunction(p) for p in pts], atol=1e-12)


def test_submesh_keeps_only_used_vertices():
    v, t = sphere(500)
    keep = np.zeros(len(t), bool)
    keep[:10] = True
    s = submesh(v, t, keep)
    assert len(s.triangles) == 10 and np.allclose(s.vertices[s.triangles], v[t[:10]])
    assert len(s.vertices) == len(np.unique(t[:10]))


def test_random_patch_keeps_about_the_drawn_share():
    v, t = sphere(4000)
    for seed in range(5):
        keep, settings = random_patch(v, t, np.random.default_rng(seed))
        amount = settings["partial_surface_amount"]
        assert 0.1 <= amount <= 1.0
        kept_points = np.unique(t[keep]).size / len(v)
        assert amount - 0.08 < kept_points < amount + 0.1


def test_gaussian_noise_has_the_drawn_sigma():
    v, t = sphere(4000)
    ranges = NoiseRanges(perlin_amplitude=(0.0, 0.0), sigma=(0.002, 0.002), holes=False)
    noisy, params = add_noise(Surface(v, t), np.random.default_rng(0), ranges)
    assert len(noisy.vertices) == len(v) and params["gaussian_noise_sigma"] == 0.002
    assert np.std(noisy.vertices - v) == pytest.approx(0.002, rel=0.05)


def test_holes_drop_points_and_their_triangles():
    v, t = sphere(4000)
    noisy, params = add_noise(Surface(v, t), np.random.default_rng(3), NoiseRanges(sigma=(0.0, 0.0),
                                                                                  perlin_amplitude=(0.0, 0.0)))
    assert 0.3 * len(v) < len(noisy.vertices) < len(v) and 1 <= params["sparsify_frequency"] <= 5
    assert noisy.triangles.max() < len(noisy.vertices)


def test_covered_fraction_of_a_clean_copy_is_its_share_of_the_surface():
    v, t = sphere(4000)
    full = Surface(v, t)
    half = submesh(v, t, v[t].mean(1)[:, 2] > 0)
    assert covered_fraction(full.area, half, half) == pytest.approx(half.area / full.area, rel=0.03)
