"""M6 in the window: snapshots, the stage 3 against stage 1 difference view, the reference, export and Compute
Final (needs a display). The physics is the real session on the fake backend; the test moves the liver itself."""
from __future__ import annotations

import json

import numpy as np
import pytest

from simapp.domain.types import Quality
from simapp.engine.modules.registry import default_modules
from tests.app.fakes import FakeFinalJob, InProcessClient


@pytest.fixture
def window(qtbot, provider, prepared, phantom_ref, tmp_path):
    from simapp.app.main_window import MainWindow
    w = MainWindow(lambda root: provider, default_modules(), InProcessClient(prepared), FakeFinalJob(),
                   tmp_path / "runs")
    qtbot.addWidget(w)
    w.show()
    with qtbot.waitSignal(w.case_shown, timeout=120_000):
        w.open_case(phantom_ref.path, Quality.INTERACTIVE)
    return w


def run_and_move(w, preset, shift_m):
    """Apply a preset, run one step with the liver moved by shift_m (the fake backend moves only when told)."""
    w.apply_preset(preset)
    w.run_bar.run_button.click()
    w.client.session.sim.backend.x += np.asarray(shift_m)
    w.client.step(1)


def test_stage_3_against_stage_1_difference_view(window):
    w = window
    run_and_move(w, "surgery-stage1", [0.0, 0.0, -0.001])
    w.take_snapshot()
    run_and_move(w, "surgery-stage3", [0.0, 0.0, -0.004])
    w.take_snapshot()
    assert [s.summary["preset"] for s in w.store.items] == ["surgery-stage1", "surgery-stage3"]
    w.compare_snapshots(1, 0)                                         # stage 3, coloured by its difference
    vp = w.viewport
    assert vp.mode == "snapshot" and not vp.actors["liver"].GetVisibility()
    assert np.allclose(vp.surface_view.mesh.point_data["colour"], 3.0)        # mm, everywhere
    assert "mean 3.0 mm" in w.snapshots.details.text() and "3.0 mm feet" in w.snapshots.details.text()
    assert w.snapshots.live_button.isVisible()
    w.client.step(1)                                                  # live frames carry on unseen
    assert vp.mode == "snapshot" and vp.surface_view is not None
    w.back_to_live()
    assert vp.mode == "live" and vp.surface_view is None and vp.actors["liver"].GetVisibility()


def test_a_reference_measures_the_live_movement_from_a_snapshot(window):
    w = window
    run_and_move(w, "supine-check", [0.0, -0.002, 0.0])
    w.take_snapshot()
    w.set_reference(0)
    assert w.viewport.colouring.title == "From the reference (mm)"
    w.client.session.sim.backend.x += [0.0, -0.001, 0.0]
    w.client.step(1)
    assert w.readout.reference_rows["mean"].text() == "1.0 mm"
    assert "1.0 mm back" in w.readout.reference_rows["shift"].text()
    w.set_reference(-1)
    assert w.viewport.colouring.title == "Displacement (mm)" and not w.readout.reference_title.isVisible()


def test_export_rename_and_delete(window, tmp_path, monkeypatch):
    w = window
    run_and_move(w, "supine-check", [0.001, 0.0, 0.0])
    w.take_snapshot()
    w._rename_snapshot(0, "lying flat")
    monkeypatch.setattr(w, "choose_export_folder", lambda: tmp_path / "exports")
    w.export_snapshot(0)
    (out,) = (tmp_path / "exports").iterdir()
    assert out.name.endswith("lying_flat") and (out / "liver.ply").exists()
    assert json.loads((out / "summary.json").read_text())["source"].startswith("window snapshot")
    w.delete_snapshot(0)
    assert len(w.store) == 0 and w.snapshots.list.count() == 0


def test_compute_final_runs_the_current_settings_and_adds_a_snapshot(window, tmp_path):
    w = window
    w.apply_preset("surgery-stage1")
    w.physics.controls["position.head_up"].box.setValue(25)
    w.compute_final()
    (request,) = w.final_job.requests
    assert request.quality is Quality.FINAL and request.preset == "surgery-stage1"
    assert request.overrides == {"position.head_up": 25.0}             # only what differs from the preset
    assert w.run_bar.final_progress.isVisible() and not w.run_bar.final_button.isEnabled()
    w.final_job.phase.emit("running 'surgery-stage1'")
    w.final_job.progress.emit(0.5)
    assert w.run_bar.final_progress.value() == 50
    folder = tmp_path / "final_run"                                    # what serve_run leaves: a run folder
    folder.mkdir()
    case = w.case
    rest = case.liver_surface.vertices
    np.savez_compressed(folder / "frames.npz", frames=np.array([rest, rest + [0, 0, -0.005]]), rest=rest,
                        triangles=case.liver_surface.triangles, classes=case.labels.classes,
                        class_names=np.array(case.labels.names))
    (folder / "summary.json").write_text(json.dumps({"preset": "surgery-stage1", "case": "phantom",
                                                     "quality": "final", "time": 4.0, "settled": False,
                                                     "metrics": {}, "values": {}}))
    w.final_job.finished.emit(str(folder))
    assert not w.run_bar.final_progress.isVisible() and w.run_bar.final_button.isEnabled()
    s = w.store[-1]
    assert s.label == "Final: surgery-stage1 (+1 changed)" and s.quality is Quality.FINAL
    w.set_reference(len(w.store) - 1)                                  # another quality level: not a reference
    assert w.reference_index is None


def test_the_final_job_process_reports_and_finishes(qtbot, provider, phantom_ref, tmp_path):
    """The real background process (at Interactive quality, to keep it quick: the job doesn't care)."""
    from functools import partial

    from simapp.app.final_job import FinalJob
    from simapp.app.main import make_simulator
    from simapp.io.runs import RunRequest
    job = FinalJob(partial(make_simulator, provider.pipeline.cache.root), tmp_path)
    phases = []
    job.phase.connect(phases.append)
    with qtbot.waitSignal(job.finished, timeout=180_000) as done:
        job.start(RunRequest(phantom_ref.path, Quality.INTERACTIVE, "supine-check-pins", {"solver.max_time": 0.1}))
    assert (tmp_path / done.args[0].split("/")[-1] / "summary.json").exists()
    assert any("supine-check-pins" in p for p in phases) and not job.running


def test_a_snapshot_goes_into_the_training_set(window, tmp_path, qtbot, monkeypatch):
    w = window
    run_and_move(w, "surgery-stage1", [0.0, -0.002, -0.003])
    w.take_snapshot()
    monkeypatch.setattr(w, "choose_training_folder", lambda force=False: tmp_path / "training")
    task = w.add_to_training_set(0)
    with qtbot.waitSignal(task.done, timeout=120_000) as done:
        pass
    folder = done.args[0]
    assert folder.name == "000000" and (folder / "liver_volume_f0.vtk").exists()
    assert (folder / "liver_surface_f1.vtp").exists() and (folder / "transforms.json").exists()
