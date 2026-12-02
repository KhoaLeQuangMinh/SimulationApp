"""The M0 skeleton: every module imports, the data types build, and the interfaces can be implemented."""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1] / "simapp"
NEEDS_DISPLAY_OR_SOFA = {"simapp.app.main", "simapp.engine.sofa.smoke"}


def test_every_module_imports():
    for f in sorted(PKG.rglob("*.py")):
        name = ".".join(f.relative_to(PKG.parent).with_suffix("").parts).removesuffix(".__init__")
        if name not in NEEDS_DISPLAY_OR_SOFA:
            importlib.import_module(name)


def test_parameter_key_and_kinds():
    from simapp.domain.params import Parameter, ParamKind
    p = Parameter("co2", "gas_ml", "Gas volume", 1.5e-3, ParamKind.LIVE, unit="m3", display_unit="ml",
                  display_scale=1e6)
    assert p.key == "co2.gas_ml"
    assert {k.value for k in ParamKind} == {"live", "restart", "prepare"}


def test_support_region_data():
    from simapp.domain.support import Provenance, SupportKind, SupportRegion, SupportSet, SurfacePatch
    patch = SurfacePatch(points=np.zeros((3, 3)), weights=np.full(3, 1 / 3))
    r = SupportRegion("ivc", SupportKind.SPRING, patch, Provenance.MEASURED, stiffness=5000.0)
    assert SupportSet((r,)).names() == ("ivc",)


def test_ports_can_be_implemented_by_fakes():
    from simapp.ports.backend import PhysicsBackend
    from simapp.ports.case_provider import CaseProvider

    class FakeBackend:
        def build(self, spec): ...
        def step(self, dt): ...
        def positions(self): return np.zeros((1, 3))
        def surface_positions(self): return np.zeros((1, 3))
        def velocities(self): return np.zeros((1, 3))
        def set_gravity(self, g): ...
        def set_surface_forces(self, forces): ...
        def set_spring_group(self, name, nodes, stiffness): ...
        def set_material(self, young, poisson): ...
        def reset(self): ...

    class FakeCases:
        def available_cases(self): return []
        def preparation_parameters(self): return []
        def is_prepared(self, ref, quality, values): return False
        def prepare(self, ref, quality, values, progress): raise NotImplementedError
        def full_resolution(self, ref, values): raise NotImplementedError

    assert isinstance(FakeBackend(), PhysicsBackend)
    assert isinstance(FakeCases(), CaseProvider)
