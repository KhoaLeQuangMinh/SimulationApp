"""Main window (docs/PLAN.md, section 10): top bar (case, quality, preset), panels on the left (scene, physics,
supports, camera), the 3D view with the run bar in the centre, the readout and the snapshots on the right.

It receives its collaborators from the composition root (main.py): a provider factory for preparing cases, the
physics modules (for their parameter declarations only) and a SimulationClient for the physics process. It sends
commands and draws the frames it gets back; it never touches SOFA.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from simapp import __version__
from simapp.app.background import BackgroundTask
from simapp.app.case_loader import CaseLoader
from simapp.app.panels.camera_panel import CameraPanel
from simapp.app.panels.param_panel import ParamPanel
from simapp.app.panels.readout import ReadoutPanel
from simapp.app.panels.run_bar import RunBar
from simapp.app.panels.scene_panel import ScenePanel
from simapp.app.panels.snapshots_panel import SnapshotsPanel
from simapp.app.panels.supports_panel import SupportsPanel
from simapp.app.viewport import frames
from simapp.app.viewport.colormaps import difference_colouring, displacement_colouring
from simapp.app.viewport.viewport import Viewport
from simapp.domain import camera as cam
from simapp.domain.metrics import describe_shift
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import CaseRef, Mesh, PreparedCase, Quality
from simapp.engine import changes
from simapp.engine.commands import Build, LoadCase, Pause, Reset, Run, SetValues
from simapp.engine.presets import PRESETS
from simapp.engine.session import Frame, Status
from simapp.io.export import export_snapshot
from simapp.io.runs import RunRequest
from simapp.io.snapshots import Snapshot, SnapshotStore, compare, from_frame, from_run
from simapp.io.training_export import SampleSettings, export_training_sample
from simapp.ports.case_provider import CaseProvider

ProviderFactory = Callable[[Path], CaseProvider]          # data root -> provider
DEFAULT_PRESET = "supine-check"                           # anatomical supports, lying flat (docs/PLAN.md, defaults)
MOVED = (Status.RUNNING, Status.PAUSED, Status.SETTLED, Status.STOPPED, Status.UNSTABLE)


def scroll(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    area = QtWidgets.QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    return area


class MainWindow(QtWidgets.QMainWindow):
    case_shown = QtCore.Signal(object)                    # PreparedCase, after it is on screen
    frame_shown = QtCore.Signal(object)                   # Frame, after it is drawn

    def __init__(self, provider_for: ProviderFactory, modules: list, client, final_job=None,
                 runs_root: Path = Path("runs"), off_screen: bool = False):
        super().__init__()
        self.provider_for, self.modules, self.client = provider_for, modules, client
        self.final_job, self.runs_root = final_job, Path(runs_root)
        self.store = SnapshotStore()
        self.reference_index: int | None = None
        self.training_dir: Path | None = None             # chosen once per session
        self.camera_values: ParamValues = dict(cam.DEFAULTS)
        self.random_camera = False                        # training samples: a random view from the front each
        self._tasks: list[BackgroundTask] = []
        self.ref: CaseRef | None = None
        self.quality = Quality.INTERACTIVE
        self.case: PreparedCase | None = None
        self.values: ParamValues = {}
        self.prepare_values: ParamValues = {}
        self._prepare_parameters: list[Parameter] = []
        self.preset = DEFAULT_PRESET
        self.last: Frame | None = None
        self.physics: ParamPanel | None = None
        self.supports: SupportsPanel | None = None
        self._loader: CaseLoader | None = None
        self.setWindowTitle(f"SimulationApp {__version__}")

        self.viewport = Viewport(self, off_screen=off_screen)
        self.scene = ScenePanel(self.viewport)
        self.run_bar = RunBar()
        self.readout = ReadoutPanel()
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(scroll(self.scene), "Scene")
        self.tabs.addTab(scroll(QtWidgets.QLabel("Open a case first.")), "Physics")
        self.tabs.addTab(scroll(QtWidgets.QLabel("Open a case first.")), "Supports")
        self.camera_panel = CameraPanel()
        self.camera_panel.set_values(self.camera_values)
        self.tabs.addTab(scroll(self.camera_panel), "Camera")
        self.tabs.setMinimumWidth(370)
        centre = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(centre)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.viewport.widget, 1)
        v.addWidget(self.run_bar)
        self.snapshots = SnapshotsPanel(self.store)
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.addWidget(scroll(self.readout))
        right.addWidget(self.snapshots)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)
        right.setSizes([520, 380])
        right.setMinimumWidth(300)
        splitter = QtWidgets.QSplitter()
        for w in (self.tabs, centre, right):
            splitter.addWidget(w)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self.addToolBar(self._top_bar())
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("No case loaded: File > Open case…")
        self._menus()

        self.run_bar.run.connect(lambda: self.client.submit(Run()))
        self.run_bar.pause.connect(lambda: self.client.submit(Pause()))
        self.run_bar.reset.connect(self.reset)
        self.client.frame.connect(self._on_frame)
        self.client.stopped.connect(self._on_physics_stopped)
        self.snapshots.take.connect(self.take_snapshot)
        self.snapshots.show_one.connect(self.show_snapshot)
        self.snapshots.compare.connect(self.compare_snapshots)
        self.snapshots.reference.connect(self.set_reference)
        self.snapshots.export.connect(self.export_snapshot)
        self.snapshots.training.connect(self.add_to_training_set)
        self.snapshots.delete.connect(self.delete_snapshot)
        self.snapshots.renamed.connect(self._rename_snapshot)
        self.snapshots.live.connect(self.back_to_live)
        self.camera_panel.changed.connect(self.change_camera)
        self.camera_panel.shown.connect(self.show_camera)
        self.camera_panel.look.connect(self.viewport.look_through)
        self.camera_panel.umbilicus.connect(self.camera_through_umbilicus)
        self.camera_panel.random_view.connect(lambda on: setattr(self, "random_camera", on))
        self.viewport.on_camera = self._camera_placed
        self.run_bar.compute_final.connect(self.compute_final)
        self.run_bar.final_button.setEnabled(final_job is not None)
        if final_job is not None:
            self.run_bar.cancel_final.connect(final_job.cancel)
            final_job.phase.connect(lambda text: self.run_bar.final_step(phase=text))
            final_job.progress.connect(lambda f: self.run_bar.final_step(fraction=f))
            final_job.finished.connect(self._final_done)
            final_job.failed.connect(self._final_failed)
        self.client.start()                               # loading SOFA takes a few seconds: start it now
        self.resize(1500, 900)

    # -- layout -------------------------------------------------------------------------------------------------
    def _top_bar(self) -> QtWidgets.QToolBar:
        bar = QtWidgets.QToolBar("Case")
        bar.setMovable(False)
        open_btn = QtWidgets.QPushButton("Open case…")
        open_btn.clicked.connect(self.choose_case)
        self.case_label = QtWidgets.QLabel("  no case  ")
        bar.addWidget(open_btn)
        bar.addWidget(self.case_label)
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" Quality: "))
        self.quality_buttons = {}
        group = QtWidgets.QButtonGroup(self)
        for q, label in ((Quality.INTERACTIVE, "Interactive"), (Quality.FINAL, "Final")):
            b = QtWidgets.QRadioButton(label)
            b.setChecked(q is self.quality)
            b.toggled.connect(lambda on, q=q: on and self.set_quality(q))
            group.addButton(b)
            bar.addWidget(b)
            self.quality_buttons[q] = b
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" Preset: "))
        self.preset_combo = QtWidgets.QComboBox()
        for name, p in PRESETS.items():
            self.preset_combo.addItem(name)
            self.preset_combo.setItemData(self.preset_combo.count() - 1, p.description, QtCore.Qt.ToolTipRole)
        self.preset_combo.setCurrentText(self.preset)
        self.preset_combo.setToolTip("A named scenario: sets every setting, back to the CT shape")
        self.preset_combo.textActivated.connect(self.apply_preset)
        bar.addWidget(self.preset_combo)
        return bar

    def _menus(self) -> None:
        file = self.menuBar().addMenu("File")
        act = QtGui.QAction("Open case…", self)
        act.setShortcut(QtGui.QKeySequence.Open)
        act.triggered.connect(self.choose_case)
        file.addAction(act)
        choose = QtGui.QAction("Training dataset folder…", self)
        choose.triggered.connect(lambda: self.choose_training_folder(force=True))
        file.addAction(choose)
        sim = self.menuBar().addMenu("Simulation")
        for label, key, slot in (("Run / pause", "Space", self.toggle_run), ("Reset to the CT shape", "R", self.reset),
                                 ("Take a snapshot", "S", self.take_snapshot),
                                 ("Compute Final", "Ctrl+F", self.compute_final)):
            a = QtGui.QAction(label, self)
            a.setShortcut(key)
            a.triggered.connect(slot)
            sim.addAction(a)
        view = self.menuBar().addMenu("View")
        for name, v in frames.VIEWS.items():
            a = QtGui.QAction(v.label, self)
            a.setShortcut(v.key)
            a.triggered.connect(lambda _=False, n=name: self.viewport.set_view(n))
            view.addAction(a)
        view.addSeparator()
        for label, key, slot in (("Table tilts / patient fixed", "T", self.scene.toggle_table_mode),
                                 ("Next liver colouring", "C", self.scene.cycle_colour)):
            a = QtGui.QAction(label, self)
            a.setShortcut(key)
            a.triggered.connect(slot)
            view.addAction(a)

    # -- cases --------------------------------------------------------------------------------------------------
    def choose_case(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Case folder (ct.nii.gz + segmentations/)")
        if d:
            self.open_case(Path(d))

    def open_case(self, case_dir: Path, quality: Quality | None = None) -> None:
        case_dir = Path(case_dir).resolve()
        if not (case_dir / "ct.nii.gz").exists():
            self._error(f"{case_dir} has no ct.nii.gz: choose a TotalSegmentator case folder.")
            return
        if self.ref is None or self.ref.path != case_dir:       # a new patient: start from the default preset
            self.prepare_values, self.values, self.preset = {}, {}, DEFAULT_PRESET
            self.preset_combo.setCurrentText(self.preset)
        self.ref = CaseRef(case_dir.name, case_dir)
        if quality is not None:
            self.quality = quality
            with QtCore.QSignalBlocker(self.quality_buttons[quality]):
                self.quality_buttons[quality].setChecked(True)
        self._load()

    def set_quality(self, quality: Quality) -> None:
        if quality is self.quality:
            return
        self.quality = quality
        if self.ref:
            self._load()

    def _load(self) -> None:
        if self._loader and self._loader.isRunning():
            self._loader.wait()                           # one preparation at a time
        provider = self.provider_for(self.ref.path.parent)
        self._prepare_parameters = provider.preparation_parameters()
        cached = provider.is_prepared(self.ref, self.quality, self.prepare_values)
        self.statusBar().showMessage(f"{'Loading' if cached else 'Preparing (first time, a few minutes)'} "
                                     f"{self.ref.name} at {self.quality.value} quality…")
        self.progress.setValue(0)
        self.progress.show()
        self._loader = CaseLoader(provider, self.ref, self.quality, self, values=dict(self.prepare_values))
        self._loader.progress.connect(self._on_progress)
        self._loader.loaded.connect(self._on_loaded)
        self._loader.failed.connect(self._error)
        self._loader.start()

    def _on_progress(self, step: str, fraction: float) -> None:
        self.progress.setValue(int(fraction * 100))
        self.progress.setFormat(f"{step} %p%")

    def _on_loaded(self, case: PreparedCase) -> None:
        self.case, self.last = case, None
        self.viewport.show_case(case)
        if self.reference_index is not None and not self.store[self.reference_index].fits(case):
            self.reference_index = None                   # a reference must be on the live mesh
        self.viewport.set_reference(self._reference_surface())
        self.snapshots.set_showing(False)
        self.snapshots.refresh(self.reference_index)
        self.scene.show_case()
        self.camera_panel.umbilicus_button.setEnabled("umbilicus" in case.landmarks)
        self._make_panels(case)
        self.readout.clear()
        self.progress.hide()
        self.case_label.setText(f"  {case.ref.name}  ")
        self.statusBar().showMessage(
            f"{case.ref.name}, {case.quality.value}: liver {len(case.liver_surface.triangles):,} triangles, "
            f"{len(case.liver_volume.tetrahedra):,} tetrahedra, {len(case.anatomy)} anatomy layers")
        self._send_case()
        self.case_shown.emit(case)

    def _send_case(self) -> None:
        """Give the physics process the case and the scenario: the current settings, or the preset's."""
        self.client.submit(LoadCase(self.case.ref, self.case.quality, dict(self.prepare_values)))
        self.client.submit(Build(self.values or self._preset_values(self.preset)))

    def _make_panels(self, case: PreparedCase) -> None:
        params = [p for m in self.modules if hasattr(m, "parameters") for p in m.parameters()]
        params += self._prepare_parameters
        defaults = {p.key: p.default for p in params}

        def kind_of(key: str) -> ParamKind:
            return changes.kind_of(key, self.modules, case)
        self.physics = ParamPanel(params, kind_of)
        self.supports = SupportsPanel(case, params, kind_of)
        for panel, title, index in ((self.physics, "Physics", 1), (self.supports, "Supports", 2)):
            panel.set_values({**defaults, **self.prepare_values, **(self.values or self._preset_values(self.preset))})
            panel.changed.connect(self.change)
            self.tabs.removeTab(index)
            self.tabs.insertTab(index, scroll(panel), title)
        self.supports.highlight.connect(self._highlight)

    # -- scenario and settings ----------------------------------------------------------------------------------
    def _defaults(self) -> ParamValues:
        return {p.key: p.default for m in self.modules if hasattr(m, "parameters") for p in m.parameters()}

    def _preset_values(self, name: str) -> ParamValues:
        return {**self._defaults(), **PRESETS[name].values}

    def apply_preset(self, name: str) -> None:
        self.preset = name
        with QtCore.QSignalBlocker(self.preset_combo):
            self.preset_combo.setCurrentText(name)
        self.values = self._preset_values(name)
        if self.case is not None:
            self.client.submit(Build(self.values))

    def change(self, key: str, value) -> None:
        """A setting changed in a panel: apply it the way its kind needs."""
        kind = changes.kind_of(key, self.modules, self.case)
        if kind is ParamKind.PREPARE:
            if not self.confirm("Prepare the case again with this setting? Unaffected steps come from the cache, "
                                "and the simulation restarts from the CT shape."):
                self._revert()
                return
            self.prepare_values[key] = value
            self._load()
            return
        if kind is ParamKind.RESTART and self.last is not None and self.last.status in MOVED and self.last.time > 0:
            if not self.confirm("This setting rebuilds the simulation: restart from the CT shape?"):
                self._revert()
                return
        self.values = {**self.values, key: value}
        self.client.submit(SetValues({key: value}))

    def confirm(self, question: str) -> bool:
        return QtWidgets.QMessageBox.question(self, "SimulationApp", question) == QtWidgets.QMessageBox.Yes

    def _revert(self) -> None:
        for panel in (self.physics, self.supports):
            if panel is not None:
                panel.set_values({**self.prepare_values, **self.values})

    def toggle_run(self) -> None:
        if self.run_bar.last is Status.RUNNING:
            self.client.submit(Pause())
        elif self.case is not None:
            self.client.submit(Run())

    def reset(self) -> None:
        if self.case is None:
            return
        if not self.client.alive:                         # the physics process stopped: start a new one
            self._send_case()
        else:
            self.client.submit(Reset())

    def _highlight(self, name: str) -> None:
        self.viewport.highlight_region(name)
        self.scene.show_colour(self.viewport.colour_by.key)

    # -- the laparoscope (Camera tab) ------------------------------------------------------------------------------
    def change_camera(self, key: str, value) -> None:
        self.camera_values = {**self.camera_values, key: value}
        self.viewport.set_laparoscope(self.camera_values)

    def show_camera(self, on: bool) -> None:
        """Draw the laparoscope and colour the liver by what it sees (back to displacement when hidden)."""
        self.viewport.set_camera_visible(on)
        if on or self.viewport.colour_by.key == "camera":
            self.viewport.set_colour_by("camera" if on else "displacement")
            self.scene.show_colour(self.viewport.colour_by.key)

    def camera_through_umbilicus(self) -> None:
        """Turn the camera to look from the umbilical port, the wall there lifted by the CO2."""
        if self.case is None or "umbilicus" not in self.case.landmarks:
            return
        port = self.case.landmarks["umbilicus"] + np.array([0.0, self.camera_values["camera.wall_lift"], 0.0])
        right, feet = cam.angles_toward(port, self.viewport.positions(), self.camera_values)
        for key, value in (("camera.from_right", right), ("camera.from_feet", feet)):
            p = next(p for p in cam.PARAMETERS if p.key == key)
            self.camera_values[key] = float(np.clip(value, p.minimum, p.maximum))
        self.camera_panel.set_values(self.camera_values)
        self.viewport.set_laparoscope(self.camera_values)

    def _camera_placed(self, camera: cam.Camera, seen_share: float) -> None:
        where = ""
        if self.viewport.skin is not None:
            depth = self.viewport.skin.depth(camera.position)
            if depth is None:
                where = " It is beyond the side of the body."
            elif depth >= 0:
                where = f" The lens is {depth * 1000:.0f} mm behind the CT's skin."
            else:
                where = (f" The lens is {-depth * 1000:.0f} mm in front of the CT's skin, inside the wall the CO2 "
                         f"lifts by {self.camera_values['camera.wall_lift'] * 1000:.0f} mm.")
        asked = self.camera_values["camera.distance"]
        short = f" (the abdominal wall is nearer than the {asked * 1000:.0f} mm asked)" if camera.limited else ""
        self.camera_panel.details.setText(
            f"Sees {seen_share * 100:.0f}% of the liver surface shown. Lens {camera.distance * 1000:.0f} mm from the "
            f"point it looks at{short}.{where}")

    # -- frames -------------------------------------------------------------------------------------------------
    def _on_frame(self, frame: Frame) -> None:
        if self.case is None:
            return
        n = len(self.case.liver_surface.vertices)
        if frame.surface_positions is not None and len(frame.surface_positions) != n:
            return                                        # from the previous case or quality level
        self.last = frame
        if frame.values:
            self.values = frame.values
            self.viewport.set_tilt(frame.values["position.head_up"], frame.values["position.left_down"])
            for panel in (self.physics, self.supports):
                if panel is not None:
                    panel.set_values(frame.values)
        self.viewport.show_frame(frame)
        self.readout.update_frame(frame, self.case, self._reference())
        self.run_bar.update_frame(frame)
        self.frame_shown.emit(frame)

    def _on_physics_stopped(self, message: str) -> None:
        self.run_bar.status.setText(f"{message} Press Reset to start it again.")
        self.run_bar.status.setStyleSheet("color: #c62828; font-weight: 600")
        self.run_bar.reset_button.setEnabled(True)
        self.statusBar().showMessage(message)

    def _error(self, message: str) -> None:
        self.progress.hide()
        self.statusBar().showMessage(message.splitlines()[0])
        QtWidgets.QMessageBox.warning(self, "SimulationApp", message[:2000])

    # -- snapshots and Final ------------------------------------------------------------------------------------
    def _reference(self) -> Snapshot | None:
        return None if self.reference_index is None else self.store[self.reference_index]

    def _reference_surface(self):
        r = self._reference()
        return None if r is None else r.surface

    def take_snapshot(self) -> None:
        f = self.last
        if self.case is None or f is None:
            return
        label = f"{self.preset}, t = {f.time:.1f} s" + (", settled" if f.status is Status.SETTLED else "")
        self.store.add(from_frame(label, self.case, f, self.preset, PRESETS[self.preset].description))
        self.snapshots.refresh(self.reference_index)
        self.statusBar().showMessage(f"Snapshot taken: {label}")

    def show_snapshot(self, index: int) -> None:
        s, r = self.store[index], self._reference()
        if r is not None and r is not s and r.same_mesh(s):
            c = displacement_colouring(s.surface, r.surface, self.viewport.colour_options.auto_scale,
                                       f"From {r.label} (mm)")
        else:
            c = displacement_colouring(s.surface, s.rest, self.viewport.colour_options.auto_scale,
                                       "Displacement (mm)")
        self.viewport.show_surface(Mesh(s.surface, s.triangles), c, outline=Mesh(s.rest, s.triangles))
        self.snapshots.set_showing(True)
        m = s.summary["metrics"]
        self.snapshots.details.setText(
            f"Showing {s.label} ({s.quality.value}, t = {s.summary['time']:.1f} s"
            f"{', settled' if s.summary['settled'] else ''}): movement from the CT shape max "
            f"{m['max_displacement']['value'] * 1000:.1f} mm, mean {m['mean_displacement']['value'] * 1000:.1f} mm. "
            "The CT shape is the faint wireframe.")

    def compare_snapshots(self, first: int, second: int) -> None:
        a, b = self.store[first], self.store[second]
        diff, by_region = compare(a, b)
        c = difference_colouring(diff.per_point, self.viewport.colour_options.auto_scale,
                                 "Difference (mm)")
        self.viewport.show_surface(Mesh(a.surface, a.triangles), c, outline=Mesh(b.surface, b.triangles))
        self.snapshots.set_showing(True)
        how = "point to point" if diff.point_to_point else "each point to the other surface (different meshes)"
        top = sorted(by_region.items(), key=lambda kv: -kv[1])[:3]
        shift = f" Mean shift: {describe_shift(diff.shift)}." if diff.shift is not None else ""
        self.snapshots.details.setText(
            f"{a.label} against {b.label} (the wireframe), {how}: mean {diff.mean * 1000:.1f} mm, "
            f"95th percentile {diff.p95 * 1000:.1f} mm, max {diff.max * 1000:.1f} mm.{shift} Most different: "
            + ", ".join(f"{name} {v * 1000:.1f} mm" for name, v in top) + ".")

    def back_to_live(self) -> None:
        self.viewport.back_to_live()
        self.snapshots.set_showing(False)
        self.snapshots.details.setText("")

    def set_reference(self, index: int) -> None:
        if index >= 0 and (self.case is None or not self.store[index].fits(self.case)):
            QtWidgets.QMessageBox.information(
                self, "SimulationApp", "A reference for the live simulation must be a snapshot of this case at the "
                f"same quality level ({self.quality.value}). Snapshots of other levels can still be compared.")
            return
        self.reference_index = None if index < 0 else index
        self.viewport.set_reference(self._reference_surface())
        self.snapshots.refresh(self.reference_index)
        if self.last is not None:
            self.readout.update_frame(self.last, self.case, self._reference())

    def export_snapshot(self, index: int) -> None:
        s = self.store[index]
        parent = self.choose_export_folder()
        if parent is None:
            return
        name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s.label)[:60]
        folder = export_snapshot(s, Path(parent) / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}")
        self.statusBar().showMessage(f"Exported {s.label} to {folder}")

    def choose_export_folder(self) -> Path | None:
        default = self.runs_root / "exports"
        default.mkdir(parents=True, exist_ok=True)
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Export the snapshot into this folder", str(default))
        return Path(d) if d else None

    def choose_training_folder(self, force: bool = False) -> Path | None:
        if self.training_dir is None or force:
            default = self.runs_root / "training"
            default.mkdir(parents=True, exist_ok=True)
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Training dataset folder (samples 000000, 000001, …)",
                                                           str(self.training_dir or default))
            if d:
                self.training_dir = Path(d)
        return self.training_dir

    def add_to_training_set(self, index: int) -> BackgroundTask | None:
        """Write the snapshot as the next sample of the training dataset (io/training_export.py)."""
        s = self.store[index]
        if s.nodes_moved is None or self.ref is None or s.case != self.ref.name:
            QtWidgets.QMessageBox.information(
                self, "SimulationApp", "Training samples need a snapshot of the open case taken with this version "
                "(it records how the whole liver volume moved).")
            return None
        dataset = self.choose_training_folder()
        if dataset is None:
            return None
        provider, ref, prepare = self.provider_for(self.ref.path.parent), self.ref, dict(self.prepare_values)
        settings = SampleSettings(camera=dict(self.camera_values), random_camera=self.random_camera)
        skin = self.viewport.skin
        task = BackgroundTask(lambda: export_training_sample(s, provider.full_resolution(ref, prepare), dataset,
                                                             settings=settings, skin=skin))
        task.done.connect(lambda folder: self.statusBar().showMessage(f"Training sample written: {folder}"))
        task.failed.connect(lambda msg: self._error(f"Could not write the training sample: {msg}"))
        task.finished.connect(lambda: self._tasks.remove(task) if task in self._tasks else None)
        self._tasks.append(task)
        self.statusBar().showMessage(f"Writing {s.label} to the training set {dataset}…")
        task.start()
        return task

    def delete_snapshot(self, index: int) -> None:
        if self.reference_index is not None:
            if index == self.reference_index:
                self.set_reference(-1)
            elif index < self.reference_index:
                self.reference_index -= 1
        self.store.remove(index)
        self.snapshots.refresh(self.reference_index)

    def _rename_snapshot(self, index: int, label: str) -> None:
        if label.strip():
            self.store[index].label = label.strip()
        self.snapshots.refresh(self.reference_index)

    def compute_final(self) -> None:
        if self.case is None or self.final_job is None or self.final_job.running:
            return
        preset = self._preset_values(self.preset)
        overrides = {k: v for k, v in self.values.items() if preset.get(k) != v}
        self.final_job.start(RunRequest(self.ref.path, Quality.FINAL, self.preset, overrides,
                                        dict(self.prepare_values)))
        self._final_label = self.preset + (f" (+{len(overrides)} changed)" if overrides else "")
        self.run_bar.final_started()
        self.statusBar().showMessage(f"Computing {self._final_label} at Final quality in the background…")

    def _final_done(self, folder: str) -> None:
        self.run_bar.final_ended()
        self.store.add(from_run(Path(folder), f"Final: {self._final_label}"))
        self.snapshots.refresh(self.reference_index)
        self.statusBar().showMessage(f"Final result added as a snapshot (saved in {folder})")

    def _final_failed(self, message: str) -> None:
        self.run_bar.final_ended()
        self.statusBar().showMessage(f"Compute Final: {message}")
        if message != "cancelled":
            QtWidgets.QMessageBox.warning(self, "SimulationApp", f"Compute Final failed: {message}")

    def closeEvent(self, event) -> None:
        if self.final_job is not None:
            self.final_job.cancel()
        for task in list(self._tasks):
            task.wait()
        if self._loader and self._loader.isRunning():
            self._loader.wait()
        self.client.stop()
        self.viewport.close()
        super().closeEvent(event)
