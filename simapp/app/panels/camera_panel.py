"""Camera panel: the laparoscope whose view becomes the partial intraoperative surface of a training sample (docs/
PLAN.md, section 9.2). Its controls are generated from domain/camera.py's declarations; it says what was asked and
shows what the window tells it, the window does the work."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from simapp.app.panels.param_panel import ControlSet
from simapp.domain import camera as cam
from simapp.domain.params import ParamKind, ParamValues


class CameraPanel(QtWidgets.QWidget):
    changed = QtCore.Signal(str, object)
    shown = QtCore.Signal(bool)              # draw the camera and colour what it sees
    look = QtCore.Signal()                   # view the liver through it
    umbilicus = QtCore.Signal()              # place it at the umbilical port
    random_view = QtCore.Signal(bool)        # training samples: a random view from the front each

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        note = QtWidgets.QLabel(
            "A laparoscope entering through the front of the abdomen. What it sees of the deformed liver becomes the "
            "partial intraoperative surface of a training sample (with PIVOTS's noise added).")
        note.setWordWrap(True)
        note.setStyleSheet("color: #444")
        lay.addWidget(note)
        buttons = QtWidgets.QGridLayout()
        self.show_box = QtWidgets.QCheckBox("Show the camera and what it sees")
        self.show_box.toggled.connect(self.shown)
        self.look_button = QtWidgets.QPushButton("Look through it")
        self.look_button.setToolTip("The 3D view becomes the camera's view; a view button (1-6) returns")
        self.look_button.clicked.connect(self.look)
        self.umbilicus_button = QtWidgets.QPushButton("Through the umbilicus")
        self.umbilicus_button.setToolTip("Turn the camera so it looks from the umbilical port (lifted by the CO2)")
        self.umbilicus_button.clicked.connect(self.umbilicus)
        buttons.addWidget(self.show_box, 0, 0, 1, 2)
        buttons.addWidget(self.look_button, 1, 0)
        buttons.addWidget(self.umbilicus_button, 1, 1)
        lay.addLayout(buttons)
        self.set = ControlSet(self)
        self.set.changed.connect(self.changed)
        for p in cam.PARAMETERS:
            lay.addWidget(self.set.add(p, ParamKind.LIVE))
        box = QtWidgets.QGroupBox("Training samples")
        v = QtWidgets.QVBoxLayout(box)
        self.random_box = QtWidgets.QCheckBox("A random view from the front for each sample")
        parts = []
        for key, (lo, hi) in cam.RANDOM_RANGES.items():
            p = next(p for p in cam.PARAMETERS if p.key == key)
            parts.append(f"{p.label.lower()} {lo * p.display_scale:g} to {hi * p.display_scale:g}")
        self.random_box.setToolTip("Instead of the view set above, each sample gets its own: " + "; ".join(parts) +
                                   " (degrees, mm); 16:9 or 4:3. The noise is drawn for each sample either way.")
        self.random_box.toggled.connect(self.random_view)
        v.addWidget(self.random_box)
        lay.addWidget(box)
        self.details = QtWidgets.QLabel("")
        self.details.setWordWrap(True)
        self.details.setStyleSheet("color: #444")
        lay.addWidget(self.details)
        lay.addStretch(1)

    @property
    def controls(self):
        return self.set.controls

    def set_values(self, values: ParamValues) -> None:
        self.set.set_values(values)
