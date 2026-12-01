"""Main window (docs/PLAN.md, section 10): top bar (case, quality, preset), panels on the left (scene, physics,
supports), the 3D view with the run bar in the centre, the readout on the right.

It receives its collaborators from the composition root (main.py): a provider factory for preparing cases, the
physics modules (for their parameter declarations only) and a SimulationClient for the physics process. It sends
commands and draws the frames it gets back; it never touches SOFA.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from simapp import __version__
from simapp.app.case_loader import CaseLoader
from simapp.app.panels.param_panel import ParamPanel
from simapp.app.panels.readout import ReadoutPanel
from simapp.app.panels.run_bar import RunBar
from simapp.app.panels.scene_panel import ScenePanel
from simapp.app.panels.supports_panel import SupportsPanel
from simapp.app.viewport import frames
from simapp.app.viewport.viewport import Viewport
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.types import CaseRef, PreparedCase, Quality
from simapp.engine import changes
from simapp.engine.commands import Build, LoadCase, Pause, Reset, Run, SetValues
from simapp.engine.presets import PRESETS
from simapp.engine.session import Frame, Status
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

    def __init__(self, provider_for: ProviderFactory, modules: list, client, off_screen: bool = False):
        super().__init__()
        self.provider_for, self.modules, self.client = provider_for, modules, client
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
        self.tabs.setMinimumWidth(370)
        centre = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(centre)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.viewport.widget, 1)
        v.addWidget(self.run_bar)
        right = scroll(self.readout)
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
        sim = self.menuBar().addMenu("Simulation")
        for label, key, slot in (("Run / pause", "Space", self.toggle_run), ("Reset to the CT shape", "R", self.reset)):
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
        self.scene.show_case()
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
        self.readout.update_frame(frame, self.case)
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

    def closeEvent(self, event) -> None:
        if self._loader and self._loader.isRunning():
            self._loader.wait()
        self.client.stop()
        self.viewport.close()
        super().closeEvent(event)
