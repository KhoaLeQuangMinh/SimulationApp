"""Readout (docs/PLAN.md, section 9): the live measurements of the latest frame, in display units, and the mean
movement of each part of the liver surface (by what it touches on the CT)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from simapp.domain import metrics as dm
from simapp.domain.types import PreparedCase
from simapp.engine.session import Frame
from simapp.engine.state import Metric

ORDER = ("max_displacement", "mean_displacement", "p95_displacement", "max_speed", "rigid_leak", "buoyancy", "in_gas")


def shown(m: Metric) -> str:
    """A metric in display units: lengths in mm, speeds in mm/s, fractions in %."""
    if m.unit == "m":
        return f"{m.value * 1000:.1f} mm"
    if m.unit == "m/s":
        return f"{m.value * 1000:.1f} mm/s"
    if m.unit == "":
        return f"{m.value * 100:.1f} %"
    return f"{m.value:.2f} {m.unit}"


class ReadoutPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.title = QtWidgets.QLabel("Measurements")
        self.title.setStyleSheet("font-weight: 600")
        lay.addWidget(self.title)
        self.form = QtWidgets.QFormLayout()
        self.form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)       # long labels: value below
        lay.addLayout(self.form)
        regions = QtWidgets.QLabel("Mean movement by part of the surface")
        regions.setStyleSheet("font-weight: 600; margin-top: 10px")
        lay.addWidget(regions)
        self.region_form = QtWidgets.QFormLayout()
        self.region_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        lay.addLayout(self.region_form)
        self.reference_title = QtWidgets.QLabel()
        self.reference_title.setStyleSheet("font-weight: 600; margin-top: 10px")
        self.reference_title.setWordWrap(True)
        lay.addWidget(self.reference_title)
        self.reference_form = QtWidgets.QFormLayout()
        self.reference_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        lay.addLayout(self.reference_form)
        self.reference_rows: dict[str, QtWidgets.QLabel] = {}
        self.reference_title.hide()
        lay.addStretch(1)
        self.rows: dict[str, QtWidgets.QLabel] = {}
        self.region_rows: dict[str, QtWidgets.QLabel] = {}

    def _row(self, form, rows, key: str, label: str) -> QtWidgets.QLabel:
        if key not in rows:
            value = QtWidgets.QLabel("–")
            form.addRow(label, value)
            rows[key] = value
        return rows[key]

    def clear(self) -> None:
        for form, rows in ((self.form, self.rows), (self.region_form, self.region_rows),
                           (self.reference_form, self.reference_rows)):
            while form.rowCount():
                form.removeRow(0)
            rows.clear()

    def update_frame(self, frame: Frame, case: PreparedCase, reference=None) -> None:
        """reference: a snapshot on the same mesh; its difference from the live shape is shown too."""
        m = frame.metrics
        keys = [k for k in ORDER if k in m] + sorted(k for k in m if k not in ORDER)
        for k in keys:
            self._row(self.form, self.rows, k, m[k].label or k).setText(shown(m[k]))
        for k in set(self.rows) - set(keys):
            self.rows[k].setText("–")
        if frame.surface_positions is None:
            dist = np.zeros(len(case.liver_surface.vertices))
        else:
            dist = np.linalg.norm(frame.surface_positions - case.liver_surface.vertices, axis=1)
        for name, mean in dm.region_means(dist, case.labels.classes, case.labels.names).items():
            self._row(self.region_form, self.region_rows, name, name).setText(f"{mean * 1000:.1f} mm")
        self._update_reference(frame, case, reference)

    def _update_reference(self, frame: Frame, case: PreparedCase, reference) -> None:
        on = reference is not None
        self.reference_title.setVisible(on)
        for label in self.reference_rows.values():
            label.setVisible(on)
            self.reference_form.labelForField(label).setVisible(on)
        if not on:
            return
        self.reference_title.setText(f"From the reference ({reference.label})")
        now = case.liver_surface.vertices if frame.surface_positions is None else frame.surface_positions
        d = dm.displacement(now, reference.surface)
        values = {"max": f"{d.max * 1000:.1f} mm", "mean": f"{d.mean * 1000:.1f} mm", "p95": f"{d.p95 * 1000:.1f} mm",
                  "shift": dm.describe_shift(dm.mean_shift(now, reference.surface))}
        for key, label in (("max", "Max"), ("mean", "Mean"), ("p95", "95th percentile"), ("shift", "Mean shift")):
            self._row(self.reference_form, self.reference_rows, key, label).setText(values[key])
