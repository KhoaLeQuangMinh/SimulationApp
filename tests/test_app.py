"""The window (needs a display). Most tests run the real session in this process on a fake backend
(tests/app/fakes.py), so they are fast; the last one runs the real physics process with SOFA."""
from __future__ import annotations

import numpy as np
import pytest

from simapp.domain.types import Quality
from simapp.engine.commands import Build, SetValues
from simapp.engine.modules.registry import default_modules
from simapp.engine.session import Status
from tests.app.fakes import InProcessClient


@pytest.fixture
def window(qtbot, provider, prepared):
    from simapp.app.main_window import MainWindow
    w = MainWindow(lambda root: provider, default_modules(), InProcessClient(prepared))
    qtbot.addWidget(w)
    w.show()
    return w


@pytest.fixture
def opened(window, qtbot, phantom_ref):
    with qtbot.waitSignal(window.case_shown, timeout=120_000):
        window.open_case(phantom_ref.path, Quality.INTERACTIVE)
    return window


def test_window_opens_empty(window):
    assert window.windowTitle().startswith("SimulationApp") and window.case is None


def test_a_case_opens_on_its_bed_ready_at_the_ct_shape(opened):
    w, vp = opened, opened.viewport
    assert {"liver", "bed", "liver CT shape"} <= vp.actors.keys() and set(w.case.anatomy) <= vp.actors.keys()
    for name, box in w.scene.layer_boxes.items():
        assert box.isChecked() == vp.actors[name].GetVisibility()
    assert w.last.status is Status.READY and w.run_bar.run_button.isEnabled()
    assert np.allclose(vp.liver.mesh.points, w.case.liver_surface.vertices)
    assert w.values["support.ivc.enabled"] is True                       # the default preset: supine check
    assert {"ivc", "hepatoduodenal", "stomach", "ivc_pins"} == set(w.supports.show_buttons)


def test_moving_the_liver_on_screen_never_changes_the_ct_shape(opened):
    w, vp = opened, opened.viewport
    ct = w.case.liver_surface.vertices.copy()
    moved = ct + [0.0, 0.0, 0.01]
    vp.liver.update(moved)
    assert np.allclose(vp.liver.mesh.points, moved)
    assert np.array_equal(w.case.liver_surface.vertices, ct)                       # the case keeps its CT shape
    assert np.array_equal(vp.actors["liver CT shape"].mapper.dataset.points, ct)    # and so does the wireframe
    vp.set_colour_by("displacement")
    from simapp.engine.session import Frame
    vp.show_frame(Frame(Status.RUNNING, 0.5, moved))
    assert np.allclose(vp.liver.mesh.point_data["colour"], 10.0)                    # 10 mm everywhere


def test_running_moves_the_clock_and_fills_the_readout(opened):
    w = opened
    w.run_bar.run_button.click()
    w.client.step(3)
    assert w.last.status is Status.RUNNING and w.last.time == pytest.approx(0.15)
    assert "t = 0.15 s" in w.run_bar.clock.text()
    assert w.readout.rows["max_displacement"].text().endswith("mm")
    w.toggle_run()
    assert w.last.status is Status.PAUSED


def test_a_live_setting_applies_at_once_and_tilts_the_table(opened):
    w = opened
    w.physics.controls["position.head_up"].box.setValue(20)
    assert w.client.commands[-1] == SetValues({"position.head_up": 20.0})
    assert w.viewport.tilt == (20.0, 0.0) and w.client.session.builds == 1


def test_a_restart_setting_asks_first_once_the_liver_has_moved(opened, monkeypatch):
    w = opened
    w.run_bar.run_button.click()
    w.client.step(2)
    answers = iter([False, True])
    monkeypatch.setattr(w, "confirm", lambda q: next(answers))
    control = w.physics.controls["collision.alarm_distance"]
    control.box.setValue(4.0)                                             # mm; refused: put back
    assert control.value() == pytest.approx(0.003) and w.client.session.builds == 1
    control.box.setValue(4.0)                                             # accepted: rebuilt from the CT shape
    assert w.client.session.builds == 2 and w.last.values["collision.alarm_distance"] == pytest.approx(0.004)


def test_supports_switch_and_show(opened):
    w = opened
    w.supports.controls["support.ivc.enabled"].box.setChecked(False)     # a spring: live
    assert w.client.session.builds == 1 and w.last.values["support.ivc.enabled"] is False
    w.supports.show_buttons["hepatoduodenal"].setChecked(True)
    assert w.viewport.colour_by.key == "supports" and w.viewport.colour_options.highlight == "hepatoduodenal"
    assert w.scene.colour_combo.currentData() == "supports"


def test_a_preset_sets_everything_and_co2_draws_the_gas(opened):
    w = opened
    w.apply_preset("surgery-stage1")
    assert isinstance(w.client.commands[-1], Build) and w.viewport.tilt == (20.0, 10.0)
    assert w.physics.controls["co2.enabled"].value() is True
    w.run_bar.run_button.click()
    w.client.step(2)
    assert {"gravity", "gas level", "gas region"} <= set(w.viewport.overlays.actors)
    w.physics.controls["co2.enabled"].box.setChecked(False)
    w.client.step(1)
    assert "gas level" not in w.viewport.overlays.actors


def test_every_colouring_draws_with_its_legend(opened):
    w = opened
    for _ in range(w.scene.colour_combo.count()):
        w.scene.cycle_colour()
        c = w.viewport.colouring
        assert w.viewport.colour_by.key == w.scene.colour_combo.currentData()
        rows = w.scene.legend_layout.count()
        assert rows == (len(c.categories) if c.scalars is not None else 0)      # categories listed in the panel
        assert bool(w.viewport.plotter.scalar_bars) == (c.scalars is not None and not c.categories)


def test_the_physics_process_runs_sofa_without_freezing_the_window(qtbot, provider, phantom_ref):
    """The real thing: a SOFA process, frames back across the process boundary."""
    from functools import partial

    from simapp.app.main import make_simulator
    from simapp.app.main_window import MainWindow
    from simapp.app.sim_client import SimulationClient
    client = SimulationClient(partial(make_simulator, provider.pipeline.cache.root))
    w = MainWindow(lambda root: provider, default_modules(), client)
    qtbot.addWidget(w)
    w.show()
    with qtbot.waitSignal(w.case_shown, timeout=120_000):
        w.open_case(phantom_ref.path, Quality.INTERACTIVE)
    qtbot.waitUntil(lambda: w.last is not None and w.last.status is Status.READY, timeout=120_000)
    w.run_bar.run_button.click()
    qtbot.waitUntil(lambda: w.last.time > 0.1, timeout=120_000)
    w.physics.controls["position.head_up"].box.setValue(15)
    qtbot.waitUntil(lambda: w.last.values["position.head_up"] == 15.0, timeout=30_000)
    assert w.viewport.tilt == (15.0, 0.0)
    w.close()
    assert not client.alive


def test_every_setting_in_the_panels_reaches_the_simulation(opened, monkeypatch):
    """M5 is done when each setting can be changed while running: every control, changed during a run, must arrive
    in the simulation's values (live, or by a restart from the CT shape)."""
    from simapp.app.panels.controls import BoolControl, ChoiceControl
    w = opened
    monkeypatch.setattr(w, "confirm", lambda q: True)
    w.run_bar.run_button.click()
    w.client.step(1)
    controls = {**w.physics.controls, **w.supports.controls}
    checked = 0
    for key, c in controls.items():
        if key.startswith("prepare."):
            continue                                       # these prepare the case again (tested with the pipeline)
        if isinstance(c, BoolControl):
            want = not c.value()
            c.box.setChecked(want)
        elif isinstance(c, ChoiceControl):
            want = next(x for x in c.param.choices if x != c.value())
            c.combo.setCurrentText(want)
        else:
            shown = c.lo + 0.37 * (c.hi - c.lo)
            c.box.setValue(shown)
            want = c.value()
        assert w.last.values[key] == want, key
        checked += 1
    assert checked == len([k for k in controls if not k.startswith("prepare.")]) > 30
