"""The interactive session (state machine of DIAGRAMS 4.1) against a fake backend: no SOFA, no Qt."""
from __future__ import annotations

import queue
import threading

import numpy as np
import pytest

from simapp.domain.params import ParamKind
from simapp.engine.changes import kind_of, kind_of_changes
from simapp.engine.commands import Build, LoadCase, Run, SetValues, Shutdown
from simapp.engine.modules.registry import default_modules
from simapp.engine.presets import PRESETS
from simapp.engine.session import SimulationSession, Status, serve
from simapp.engine.simulator import Simulator
from tests.engine.fakes import FakeBackend, FixedCases

SUPINE = PRESETS["supine-check"].values
QUICK = {"solver.dt": 0.05, "solver.ramp_time": 0.1, "solver.settle_hold": 0.1, "solver.stop_when_settled": True}


@pytest.fixture
def session(prepared):
    frames = []
    s = SimulationSession(Simulator(FakeBackend(), FixedCases(prepared), default_modules()), frames.append,
                          max_rate=1e9)
    s.frames = frames
    s.load(prepared.ref, prepared.quality, {})
    return s


def builds(s):
    return s.sim.backend.calls.count("build")


def test_a_build_is_ready_at_the_ct_shape(session, prepared):
    session.build(SUPINE)
    f = session.frames[-1]
    assert session.status is Status.READY and f.status is Status.READY and f.build == 1 and f.time == 0.0
    assert np.allclose(f.surface_positions, prepared.liver_surface.vertices)
    assert f.values["support.ivc.enabled"] is True and f.values["material.young"] == 5000.0


def test_run_steps_and_publishes(session):
    session.build(SUPINE)
    session.run()
    for _ in range(3):
        assert session.tick()
    f = session.frames[-1]
    assert f.status is Status.RUNNING and f.time == pytest.approx(0.15) and f.steps_per_second > 0
    session.pause()
    assert not session.tick() and session.frames[-1].status is Status.PAUSED


def test_a_live_change_applies_at_the_next_step_without_rebuilding(session):
    session.build(SUPINE)
    session.run()
    session.tick()
    session.set_values({"position.head_up": 20.0})
    session.tick()
    assert builds(session) == 1 and session.status is Status.RUNNING
    assert session.sim.backend.gravity[2] < 0                  # head-up: gravity now has a component to the feet


def test_a_restart_change_rebuilds_from_the_ct_shape_and_keeps_running(session):
    session.build(SUPINE)
    session.run()
    session.tick()
    session.set_values({"collision.alarm_distance": 0.004})
    f = session.frames[-1]
    assert builds(session) == 2 and f.build == 2 and f.time == 0.0 and session.status is Status.RUNNING
    assert f.values["collision.alarm_distance"] == 0.004


def test_what_a_change_costs(prepared):
    mods = default_modules()
    assert kind_of("position.head_up", mods, prepared) is ParamKind.LIVE
    assert kind_of("collision.enabled", mods, prepared) is ParamKind.RESTART
    assert kind_of("prepare.element_mm_final", mods, prepared) is ParamKind.PREPARE
    assert kind_of("no.such.setting", mods, prepared) is ParamKind.RESTART
    # Springs and ligaments switch live; fixed and soft-contact regions change the scene
    assert kind_of("support.ivc.enabled", mods, prepared) is ParamKind.LIVE
    assert kind_of("support.hepatoduodenal.enabled", mods, prepared) is ParamKind.LIVE
    assert kind_of("support.ivc_pins.enabled", mods, prepared) is ParamKind.RESTART
    assert kind_of("support.stomach.enabled", mods, prepared) is ParamKind.RESTART
    assert kind_of_changes({"position.head_up": 5.0, "collision.enabled": False}, mods, prepared) is ParamKind.RESTART
    assert kind_of_changes({}, mods, prepared) is ParamKind.LIVE


def test_an_invalid_scenario_refuses_to_run_until_fixed(session):
    session.build({**PRESETS["supine-pins-no-collision"].values, "support.ivc_pins.enabled": False})
    assert session.status is Status.INVALID and "Nothing attaches the liver" in session.message
    assert session.frames[-1].surface_positions is None              # nothing built: the window shows the CT shape
    session.run()
    assert session.status is Status.INVALID
    session.set_values({"support.ivc_pins.enabled": True})
    assert session.status is Status.READY


def test_detaching_the_liver_live_pauses_it_until_reattached(session):
    # Without collision only the supports hold the liver (with collision on, its neighbours would)
    session.build({**SUPINE, "collision.enabled": False, "support.stomach.enabled": False})
    session.run()
    session.tick()
    session.set_values({"support.ivc.enabled": False, "support.hepatoduodenal.enabled": False})
    assert session.status is Status.INVALID and not session.tick()
    session.set_values({"support.ivc.enabled": True})
    assert session.status is Status.PAUSED and builds(session) == 1


def test_instability_is_reported_and_reset_rebuilds(session):
    session.build(SUPINE)
    session.run()
    session.tick()
    good = session.frames[-1].surface_positions.copy()
    session.sim.backend.explode = True
    session.tick()
    f = session.frames[-1]
    assert f.status is Status.UNSTABLE and "unstable" in f.message
    assert np.allclose(f.surface_positions, good)                    # the last good shape
    session.sim.backend.explode = False
    session.reset()
    assert session.status is Status.READY and builds(session) == 2


def test_it_settles_and_a_live_change_sets_it_moving_again(session):
    session.build({**SUPINE, **QUICK})
    session.run()
    for _ in range(20):
        session.tick()
    assert session.status is Status.SETTLED
    session.set_values({"position.head_up": 10.0})
    assert session.status is Status.RUNNING


def test_max_time_counts_from_the_last_change(session):
    session.build({**SUPINE, "solver.stop_when_settled": False, "solver.max_time": 0.2})
    session.run()
    while session.tick():
        pass
    assert session.status is Status.STOPPED and session.sim.time == pytest.approx(0.2)
    session.set_values({"position.head_up": 10.0})                  # live change: another 0.2 s from here
    assert session.status is Status.RUNNING
    while session.tick():
        pass
    assert session.status is Status.STOPPED and session.sim.time == pytest.approx(0.4)


def test_overlays_are_sent_again_only_when_they_change(session):
    session.build({**SUPINE, "co2.enabled": True})
    session.run()
    session.tick()
    built, first = next(f for f in session.frames if f.status is Status.READY), session.frames[-1]
    assert "gravity" in built.overlays and "gravity" not in first.overlays and "gravity" in first.overlay_names
    assert {"gas level", "gas region"} <= set(first.overlays) <= set(first.overlay_names)   # after the first step
    session.tick()
    second = session.frames[-1]
    assert "gas level" in second.overlay_names and "gas level" not in second.overlays
    session.set_values({"co2.gas_volume": 2.5e-3})
    session.tick()
    assert "gas level" in session.frames[-1].overlays                # the level moved
    session.set_values({"co2.enabled": False})
    session.tick()
    assert "gas level" not in session.frames[-1].overlay_names       # gone: the window removes it


def test_publishing_is_limited_to_the_frame_rate(prepared):
    frames, now = [], [0.0]

    def clock():
        now[0] += 0.01
        return now[0]
    s = SimulationSession(Simulator(FakeBackend(), FixedCases(prepared), default_modules()), frames.append,
                          max_rate=10.0, clock=clock)
    s.load(prepared.ref, prepared.quality, {})
    s.build(SUPINE)
    s.run()
    n = len(frames)
    for _ in range(20):                                               # 20 steps over ~0.4 s of wall clock
        s.tick()
    assert 2 <= len(frames) - n <= 6


def test_a_failing_command_is_reported_not_raised(session):
    session.apply(SetValues({"prepare.element_mm_final": 6.0}))
    assert session.status is Status.ERROR and "prepared again" in session.frames[-1].message


def test_the_process_loop_runs_commands_until_shutdown(prepared):
    commands, events = queue.Queue(), queue.Queue()
    t = threading.Thread(target=serve, args=(lambda: Simulator(FakeBackend(), FixedCases(prepared),
                                                              default_modules()), commands, events), daemon=True)
    t.start()
    for c in (LoadCase(prepared.ref, prepared.quality), Build({**SUPINE, **QUICK}), Run()):
        commands.put(c)
    seen = []
    while not seen or seen[-1].status is not Status.SETTLED:
        seen.append(events.get(timeout=10))
    assert Status.RUNNING in {f.status for f in seen} and seen[-1].time > 0
    commands.put(Shutdown())
    t.join(timeout=5)
    assert not t.is_alive()
