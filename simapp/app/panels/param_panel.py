"""Physics panel: one collapsible section per module, its controls generated from the module's Parameter
declarations. The supports have their own panel (supports_panel.py), organised by region."""
from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtCore, QtWidgets

from simapp.app.panels.controls import ParamControl, make_control
from simapp.domain.params import Parameter, ParamKind, ParamValues

SECTIONS = {                       # module -> (title, open when the panel appears)
    "position": ("Patient position", True),
    "co2": ("CO2", True),
    "surroundings": ("Surrounding contents", True),
    "collision": ("Collision", False),
    "material": ("Liver material", False),
    "solver": ("Solver", False),
    "prepare": ("Case preparation", False),
}


class Section(QtWidgets.QWidget):
    """A titled block that opens and closes."""

    def __init__(self, title: str, opened: bool, parent=None):
        super().__init__(parent)
        self.button = QtWidgets.QToolButton(text=title, checkable=True, checked=opened)
        self.button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.button.setStyleSheet("QToolButton { border: none; font-weight: 600; }")
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(8, 0, 2, 6)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.button)
        lay.addWidget(self.body)
        self.button.toggled.connect(self._toggle)
        self._toggle(opened)

    def _toggle(self, opened: bool) -> None:
        self.button.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)
        self.body.setVisible(opened)


class ControlSet(QtCore.QObject):
    """Bookkeeping shared by the panels: the controls by key, one change signal, syncing from frames."""

    changed = QtCore.Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.controls: dict[str, ParamControl] = {}

    def add(self, p: Parameter, kind: ParamKind) -> ParamControl:
        c = make_control(p, kind)
        c.changed.connect(self.changed)
        self.controls[p.key] = c
        return c

    def set_values(self, values: ParamValues) -> None:
        for key, c in self.controls.items():
            if key in values and not c.busy() and values[key] != c.value():
                c.set_value(values[key])


class ParamPanel(QtWidgets.QWidget):
    changed = QtCore.Signal(str, object)

    def __init__(self, parameters: list[Parameter], kind_of: Callable[[str], ParamKind],
                 skip_modules: tuple[str, ...] = ("support",), parent=None):
        super().__init__(parent)
        self.set = ControlSet(self)
        self.set.changed.connect(self.changed)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)          # grow in the scroll area, never squeeze
        by_module: dict[str, list[Parameter]] = {}
        for p in parameters:
            if p.module not in skip_modules:
                by_module.setdefault(p.module, []).append(p)
        order = [m for m in SECTIONS if m in by_module] + [m for m in by_module if m not in SECTIONS]
        for module in order:
            title, opened = SECTIONS.get(module, (module.replace("_", " ").capitalize(), False))
            section = Section(title, opened)
            for p in by_module[module]:
                section.body_layout.addWidget(self.set.add(p, kind_of(p.key)))
            lay.addWidget(section)
        note = QtWidgets.QLabel("↻ restarts from the CT shape    ⚙ prepares the case again")
        note.setWordWrap(True)
        note.setStyleSheet("color: #666; margin-top: 6px")
        lay.addWidget(note)
        lay.addStretch(1)

    @property
    def controls(self) -> dict[str, ParamControl]:
        return self.set.controls

    def set_values(self, values: ParamValues) -> None:
        self.set.set_values(values)
