"""SOFA is found and steps a small scene (needs the SOFA install; see README)."""
import pytest

pytestmark = pytest.mark.sofa


def test_hanging_cube_sags_and_stays_finite():
    from simapp.engine.sofa.smoke import run
    r = run(steps=30)
    assert r.finite
    assert 0.5 < r.max_displacement_mm < 50
