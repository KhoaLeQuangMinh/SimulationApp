"""The real SOFA backend on the phantom (Interactive): each M2 preset runs a few steps and stays finite."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.engine.modules.registry import default_modules
from simapp.engine.presets import PRESETS
from simapp.engine.simulator import Simulator

pytestmark = pytest.mark.sofa


class FixedCases:
    def __init__(self, case):
        self.case = case

    def prepare(self, ref, quality, values, progress=None):
        return self.case


@pytest.mark.parametrize("preset", ["supine-pins-no-collision", "supine-pins-no-support-800", "supine-check-pins"])
def test_preset_runs_and_stays_finite(prepared, preset):
    from simapp.engine.sofa.backend import SofaBackend
    sim = Simulator(SofaBackend(), FixedCases(prepared), default_modules())
    sim.load(prepared.ref, prepared.quality)
    sim.build({**PRESETS[preset].values, "solver.dt": 0.05})
    result = sim.run(max_time=0.3)
    assert np.isfinite(result.frames[-1]).all()
    assert 0 < result.max_displacement[-1] < 0.05
    fixed = sim.backend.spec.fixed[0].nodes
    assert np.allclose(sim.backend.positions()[fixed], sim.rest[fixed])   # pins don't move


@pytest.mark.parametrize("preset", ["surgery-stage1", "surgery-stage3", "surgery-pins-1500ml"])
def test_m3_presets_run_and_stay_finite(prepared, preset):
    from simapp.engine.sofa.backend import SofaBackend
    sim = Simulator(SofaBackend(), FixedCases(prepared), default_modules())
    sim.load(prepared.ref, prepared.quality)
    sim.build(PRESETS[preset].values)
    result = sim.run(max_time=0.3)
    assert np.isfinite(result.frames[-1]).all()
    assert 0 < result.max_displacement[-1] < 0.05
