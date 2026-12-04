"""The Camera tab in the window (needs a display): the laparoscope drawn and what it sees coloured, a view through
it, the umbilical port, and its settings carried into a training sample."""
from __future__ import annotations

import json

import numpy as np
import pytest

from simapp.domain import camera as cam
from tests.test_app_snapshots import run_and_move, window  # noqa: F401  (the window fixture)


def test_show_the_camera_and_what_it_sees(window):  # noqa: F811
    w = window
    w.tabs.setCurrentIndex(3)
    assert w.tabs.tabText(3) == "Camera"
    w.camera_panel.show_box.setChecked(True)
    vp = w.viewport
    assert vp.camera is not None and len(vp.camera_layer.actors) == 2
    assert vp.colour_by.key == "camera" and w.scene.colour_combo.currentData() == "camera"
    seen = vp.liver.mesh.point_data["colour"]
    assert 0 < seen.sum() < len(seen)                                 # part of the liver, not all of it
    assert "Sees" in w.camera_panel.details.text()
    w.camera_panel.show_box.setChecked(False)
    assert vp.camera_layer.actors == [] and vp.colour_by.key == "displacement"


def test_changing_the_angle_moves_the_camera(window):  # noqa: F811
    w = window
    w.camera_panel.show_box.setChecked(True)
    w.change_camera("camera.from_feet", 0.0)
    w.change_camera("camera.from_right", 0.0)
    c = w.viewport.camera
    d = (c.position - c.target) / c.distance
    assert np.allclose(d, [0.0, 1.0, 0.0], atol=1e-9)                  # straight in front of the abdomen
    w.change_camera("camera.from_feet", 60.0)
    assert w.viewport.camera.position[2] < w.viewport.camera.target[2]  # now toward the feet


def test_look_through_the_camera_and_back(window):  # noqa: F811
    w = window
    w.viewport.look_through()
    vp = w.viewport
    pos, focus, _ = (np.asarray(v) for v in vp.plotter.camera_position)
    assert np.allclose(pos, vp._rotation @ vp.camera.position) and np.allclose(focus, vp._rotation @ vp.camera.target)
    assert vp.plotter.camera.view_angle == pytest.approx(vp.camera.vertical_fov_deg)
    w.viewport.set_view("surgeon")
    assert not vp.looking and vp.plotter.camera.view_angle == pytest.approx(30.0)


def test_through_the_umbilicus(window):  # noqa: F811
    w = window
    assert w.camera_panel.umbilicus_button.isEnabled()
    w.camera_panel.umbilicus_button.click()
    port = w.case.landmarks["umbilicus"] + [0.0, w.camera_values["camera.wall_lift"], 0.0]
    c = cam.laparoscope(w.viewport.positions(), w.case.liver_surface.triangles, w.camera_values)
    to_port = (port - c.target) / np.linalg.norm(port - c.target)
    aim = w.viewport.positions().mean(0)
    assert np.allclose((port - aim) / np.linalg.norm(port - aim), (c.position - c.target) / c.distance, atol=1e-6)
    assert to_port @ ((c.position - c.target) / c.distance) > 0.99
    shown = w.camera_panel.controls["camera.from_feet"].value()                    # 4 significant digits
    assert shown == pytest.approx(w.camera_values["camera.from_feet"], abs=0.01)


def test_a_training_sample_uses_the_camera_tab(window, tmp_path, qtbot, monkeypatch):  # noqa: F811
    w = window
    run_and_move(w, "surgery-stage1", [0.0, -0.002, -0.003])
    w.take_snapshot()
    w.change_camera("camera.from_right", 20.0)
    w.change_camera("camera.fov", 80.0)
    monkeypatch.setattr(w, "choose_training_folder", lambda force=False: tmp_path / "training")
    task = w.add_to_training_set(0)
    with qtbot.waitSignal(task.done, timeout=120_000) as done:
        pass
    t = json.loads((done.args[0] / "transforms.json").read_text())["camera"]
    assert t["settings"]["camera.from_right"] == 20.0 and t["fov_deg"] == 80.0 and not t["random_view"]
    assert (done.args[0] / "liver_surface_partial_cam_noisy_f1.vtp").exists()
