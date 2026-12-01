"""Supports panel (docs/PLAN.md, section 10): the case's support regions, each with its kind, where it came from, an
on/off switch (cut) and its stiffness. "Show" highlights the region on the liver. The controls are generated from
RegionSupport's parameter declarations, grouped by the region they belong to."""
from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtCore, QtWidgets

from simapp.app.panels.param_panel import ControlSet
from simapp.domain.params import Parameter, ParamKind, ParamValues
from simapp.domain.support import SupportKind
from simapp.domain.types import PreparedCase

KIND_TEXT = {SupportKind.FIXED: "fixed: pinned in place",
             SupportKind.SPRING: "spring: holds both ways",
             SupportKind.LIGAMENT: "ligament: pulls only when stretched",
             SupportKind.SOFT_CONTACT: "soft contact: pushes back only when pressed"}
PREFIX = "support."


def pretty(name: str) -> str:
    return {"ivc": "IVC + hepatic veins", "ivc_pins": "IVC pins"}.get(name, name.replace("_", " ").capitalize())


class SupportsPanel(QtWidgets.QWidget):
    changed = QtCore.Signal(str, object)
    highlight = QtCore.Signal(str)                 # region name; "" = none

    def __init__(self, case: PreparedCase, parameters: list[Parameter], kind_of: Callable[[str], ParamKind],
                 parent=None):
        super().__init__(parent)
        self.set = ControlSet(self)
        self.set.changed.connect(self.changed)
        params = {p.key: p for p in parameters if p.key.startswith(PREFIX)}
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)          # grow in the scroll area, never squeeze
        if f"{PREFIX}scale" in params:
            lay.addWidget(self.set.add(params[f"{PREFIX}scale"], kind_of(f"{PREFIX}scale")))
        self.show_buttons: dict[str, QtWidgets.QPushButton] = {}
        for r in case.support_regions.regions:
            box = QtWidgets.QGroupBox()
            v = QtWidgets.QVBoxLayout(box)
            v.setSpacing(2)
            head = QtWidgets.QHBoxLayout()
            enabled_key = f"{PREFIX}{r.name}.enabled"
            if enabled_key in params:
                switch = self.set.add(params[enabled_key], kind_of(enabled_key))
                switch.box.setText(pretty(r.name) + switch.box.text()[len(params[enabled_key].label):])
                head.addWidget(switch, 1)
            else:
                head.addWidget(QtWidgets.QLabel(pretty(r.name)), 1)
            show = QtWidgets.QPushButton("Show", checkable=True)
            show.setToolTip("Highlight this region on the liver")
            show.toggled.connect(lambda on, n=r.name: self._show(n, on))
            self.show_buttons[r.name] = show
            head.addWidget(show)
            v.addLayout(head)
            info = QtWidgets.QLabel(f"{KIND_TEXT[r.kind]} · {r.provenance.value}")
            info.setWordWrap(True)
            info.setStyleSheet("color: #555")
            v.addWidget(info)
            for key, p in params.items():
                if key.startswith(f"{PREFIX}{r.name}.") and key != enabled_key:
                    v.addWidget(self.set.add(p, kind_of(key)))
            lay.addWidget(box)
        note = QtWidgets.QLabel("Unticking a region cuts it. ↻ = switching it restarts from the CT shape.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #666; margin-top: 6px")
        lay.addWidget(note)
        lay.addStretch(1)

    @property
    def controls(self):
        return self.set.controls

    def set_values(self, values: ParamValues) -> None:
        self.set.set_values(values)

    def _show(self, name: str, on: bool) -> None:
        if on:
            for other, b in self.show_buttons.items():
                if other != name and b.isChecked():
                    with QtCore.QSignalBlocker(b):
                        b.setChecked(False)
        self.highlight.emit(name if on else "")
