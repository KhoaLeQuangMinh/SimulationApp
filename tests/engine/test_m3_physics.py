"""M3 physics against the fake backend: support kinds, soft contact cut-outs, CO2, reference comparison."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.engine.modules.registry import default_modules
from simapp.engine.modules.support import total_stiffness
from simapp.engine.presets import PRESETS
from simapp.engine.scenario import MemoryStore, ScenarioRunner
from simapp.engine.simulator import Simulator
from tests.engine.fakes import FakeBackend, FixedCases


@pytest.fixture
def sim(prepared):
    s = Simulator(FakeBackend(), FixedCases(prepared), default_modules())
    s.load(prepared.ref, prepared.quality)
    return s


def regions(sim):
    return {r.name: r for r in sim.case.support_regions.regions}


def test_stage1_builds_spring_groups_that_add_up_to_each_region(sim):
    sim.build(PRESETS["surgery-stage1"].values)
    springs = sim.backend.spec.springs
    for name in ("ivc", "hepatoduodenal"):
        r = regions(sim)[name]
        groups = [g for g in springs if g.name == name or g.name.startswith(name + "~")]
        assert groups
        nodes = sum(len(g.nodes) for g in groups) if r.kind.value == "spring" else None
        if nodes:
            per_node_total = sum(g.stiffness * len(g.nodes) for g in groups)
            assert np.isclose(per_node_total, total_stiffness(r, sim.values), rtol=0.05)


def test_ligament_is_slack_at_rest_and_taut_when_pulled_away(sim):
    sim.build(PRESETS["surgery-stage1"].values)
    sim.step()
    hd = [n for n in sim.backend.springs if n.startswith("hepatoduodenal")]
    assert all(len(sim.backend.springs[n][0]) == 0 for n in hd)                     # nothing moved: slack
    r = regions(sim)["hepatoduodenal"]
    from simapp.engine.modules.support_kinds import node_map
    m = node_map(r, sim.case)
    sim.backend.x[m.nodes] += 0.002 * m.directions                                   # pull away from the duodenum
    sim.step()
    assert sum(len(sim.backend.springs[n][0]) for n in hd) == len(m.nodes)          # all taut
    sim.backend.x[m.nodes] -= 0.004 * m.directions                                   # push toward it
    sim.step()
    assert all(len(sim.backend.springs[n][0]) == 0 for n in hd)                     # slack again


def test_cut_ligament_stays_slack(sim):
    sim.build(PRESETS["surgery-stage2"].values)
    left = [n for n in sim.backend.springs if n.startswith("left_triangular")]
    if not left:
        pytest.skip("the phantom has no left triangular region")
    sim.backend.x += 0.01
    sim.step()
    assert all(len(sim.backend.springs[n][0]) == 0 for n in left)


def test_soft_contact_removes_its_own_part_of_the_collision_boundary(sim, prepared):
    sim.build(PRESETS["supine-check"].values)
    soft = [n for n in ("stomach", "kidney_fat") if n in regions(sim)]
    assert "stomach" in soft
    owner, names = prepared.container_owner, prepared.container_owner_names
    expected = set().union(*(set(np.nonzero(owner == names.index(n))[0]) for n in soft))
    removed = np.concatenate(sim.backend.spec.obstacle_removed)
    assert set(removed) == expected and len(expected) > 0
    assert len(sim.backend.spec.contact.obstacle.triangles) == len(prepared.container.triangles) - len(removed)


def test_co2_dries_the_top_and_survives_being_switched_off_and_on(sim):
    sim.build({**PRESETS["co2-flat-pins"].values, "solver.dt": 0.5})
    sim.step()
    assert sim.state().metrics["in_gas"].value > 0
    sim.set_values({"co2.enabled": False})
    sim.step()
    assert sim.state().metrics["in_gas"].value == 0
    sim.set_values({"co2.enabled": True})
    sim.step()
    assert sim.state().metrics["in_gas"].value > 0


def test_reference_is_run_once_then_reused(sim):
    store = MemoryStore()
    seen = []
    runner = ScenarioRunner(sim, store)
    a = runner.run("tilt-pins", {"solver.max_time": 0.1}, on_reference=lambda n, cached: seen.append(cached))
    b = runner.run("tilt-pins", {"solver.max_time": 0.1}, on_reference=lambda n, cached: seen.append(cached))
    assert seen == [False, True]
    assert a.comparison.reference == "supine-check-pins" and b.comparison is not None
    assert a.comparison.max == 0.0                     # the fake backend doesn't move anything


def test_a_preset_run_on_its_own_is_reused_as_a_reference(sim):
    runner = ScenarioRunner(sim, MemoryStore())
    seen = []
    runner.run("supine-check-pins", {"solver.max_time": 0.1})
    runner.run("tilt-pins", {"solver.max_time": 0.1}, on_reference=lambda n, cached: seen.append(cached))
    assert seen == [True]


def test_contact_points_can_be_denser_than_the_vertices(sim, prepared):
    from simapp.engine.modules.collision import contact_points
    from simapp.ports.backend import SceneSpec
    nv = len(prepared.liver_surface.vertices)
    few = contact_points(prepared, SceneSpec(), nv // 2, 0.01)
    many = contact_points(prepared, SceneSpec(), nv * 2, 0.01)
    assert len(few) == nv // 2 and len(many) == nv * 2
    assert len(np.unique(np.round(many, 9), axis=0)) == nv * 2              # no duplicates


def test_scenario_overrides_stay_out_of_the_reference():
    """A stiffer ligament is a change to the model: the reference gets it too. A steeper tilt is a change to the
    scenario: the supine reference stays supine."""
    from simapp.engine.modules.registry import default_modules
    from simapp.engine.presets import PRESETS
    from simapp.engine.scenario import reference_values
    defaults = {p.key: p.default for m in default_modules() for p in m.parameters()}
    ref = reference_values(defaults, PRESETS["surgery-stage2"], PRESETS["supine-check"],
                           {"support.scale": 3.0, "position.head_up": 30.0, "co2.gas_volume": 3e-3,
                            "support.left_triangular.enabled": False})
    assert ref["support.scale"] == 3.0
    assert ref["position.head_up"] == 0.0 and ref["co2.enabled"] is False
    assert ref["support.left_triangular.enabled"] is True           # the reference is the intact liver
