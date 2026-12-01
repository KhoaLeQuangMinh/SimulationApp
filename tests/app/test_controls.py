"""Controls generated from Parameter declarations: display units, live versus restart, log sliders."""
from __future__ import annotations

import pytest
from PySide6 import QtWidgets

from simapp.app.panels.controls import BoolControl, ChoiceControl, NumberControl, make_control
from simapp.domain.params import Parameter, ParamKind
from simapp.engine.modules.registry import default_modules

PARAMS = {p.key: p for m in default_modules() for p in m.parameters()}


def control(qtbot, key, kind=None):
    p = PARAMS[key]
    c = make_control(p, kind or p.kind)
    qtbot.addWidget(c)
    sent = []
    c.changed.connect(lambda k, v: sent.append((k, v)))
    return c, sent


def test_numbers_are_shown_in_display_units_and_sent_in_si(qtbot):
    c, sent = control(qtbot, "co2.gas_volume")                 # stored m3, shown ml
    assert isinstance(c, NumberControl) and c.box.value() == pytest.approx(1500)
    c.box.setValue(2000)
    assert sent == [("co2.gas_volume", 0.002)]


def test_setting_a_value_from_a_frame_sends_nothing(qtbot):
    c, sent = control(qtbot, "position.head_up")
    c.set_value(20.0)
    assert c.box.value() == pytest.approx(20) and c.slider.value() > 0 and sent == []


def test_live_settings_are_sent_while_dragging(qtbot):
    c, sent = control(qtbot, "position.head_up")
    c.slider.setSliderDown(True)
    c.slider.setValue(800)
    assert sent and sent[-1][0] == "position.head_up"


def test_restart_settings_wait_for_the_release(qtbot):
    c, sent = control(qtbot, "collision.alarm_distance")
    assert c.kind is ParamKind.RESTART and "↻" in c.findChild(QtWidgets.QLabel).text()
    c.slider.setSliderDown(True)
    c.slider.setValue(900)
    assert sent == []
    c.slider.setSliderDown(False)                                 # emits sliderReleased
    assert len(sent) == 1 and sent[0][1] == pytest.approx(c.value())


def test_wide_ranges_use_a_log_slider(qtbot):
    c, _ = control(qtbot, "support.ivc.stiffness")                # 10 - 50,000 N/m
    assert c.log
    c.set_value(5000.0)
    assert c._from_pos(c.slider.value()) == pytest.approx(5000, rel=0.01)
    t, _ = control(qtbot, "collision.tolerance")                  # 1e-8 - 1e-4
    assert t.log and t.box.text() == "1e-06"


def test_integers_stay_integers(qtbot):
    c, sent = control(qtbot, "collision.points_interactive", ParamKind.LIVE)
    c.box.setValue(400)
    assert sent == [("collision.points_interactive", 400)] and isinstance(sent[0][1], int)


def test_switches_and_choices(qtbot):
    b, sent = control(qtbot, "co2.enabled")
    assert isinstance(b, BoolControl)
    b.box.setChecked(True)
    ch, sent2 = control(qtbot, "material.formulation")
    assert isinstance(ch, ChoiceControl)
    ch.combo.setCurrentText("linear")
    assert sent == [("co2.enabled", True)] and sent2 == [("material.formulation", "linear")]


def test_a_parameter_without_a_range_still_gets_one(qtbot):
    p = Parameter("x", "y", "Something", 3.0, ParamKind.LIVE)
    c = make_control(p, p.kind)
    qtbot.addWidget(c)
    assert c.lo == 0 and c.hi == 30
