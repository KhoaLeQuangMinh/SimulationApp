"""One control per Parameter declaration (docs/PLAN.md, section 10: physics panels are generated, never hand-built).

- on/off: a checkbox; choices: a drop-down; numbers: a slider with a number box, in display units.
- A LIVE setting is sent while you drag. A RESTART or PREPARE one is sent when you let go (or press Enter),
  because each change rebuilds the simulation; it is marked ↻ (restart) or ⚙ (prepare the case again).
- Values in and out are always stored (SI) values; the control converts with display_scale.
"""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets

from simapp.domain.params import Parameter, ParamKind, ParamValue

STEPS = 1000                                    # slider resolution
MARK = {ParamKind.LIVE: "", ParamKind.RESTART: " ↻", ParamKind.PREPARE: " ⚙"}
WHAT_HAPPENS = {ParamKind.LIVE: "Applied while the simulation runs.",
                ParamKind.RESTART: "Changing this restarts the simulation from the CT shape.",
                ParamKind.PREPARE: "Changing this prepares the case again (cached steps are reused), then restarts."}


def tooltip(p: Parameter, kind: ParamKind) -> str:
    parts = [p.help, f"Source: {p.source}" if p.source else "", WHAT_HAPPENS[kind]]
    return "\n".join(x for x in parts if x)


def label(text: str) -> QtWidgets.QLabel:
    """A label that wraps, so a long name never widens the panel."""
    w = QtWidgets.QLabel(text)
    w.setWordWrap(True)
    return w


def unit_text(p: Parameter) -> str:
    u = p.display_unit or p.unit
    return f" ({u})" if u else ""


class ParamControl(QtWidgets.QWidget):
    changed = QtCore.Signal(str, object)        # key, stored value

    def __init__(self, p: Parameter, kind: ParamKind, parent=None):
        super().__init__(parent)
        self.param, self.kind = p, kind
        self._committed: ParamValue = p.default
        self.setToolTip(tooltip(p, kind))

    @property
    def key(self) -> str:
        return self.param.key

    @property
    def live(self) -> bool:
        return self.kind is ParamKind.LIVE

    def busy(self) -> bool:
        """True while the user is changing it (frames must not overwrite it then)."""
        return False

    def value(self) -> ParamValue: ...

    def set_value(self, v: ParamValue) -> None:
        """Show a value without sending it."""
        self._committed = v
        self._show(v)

    def _show(self, v: ParamValue) -> None: ...

    def _commit(self) -> None:
        v = self.value()
        if v != self._committed:
            self._committed = v
            self.changed.emit(self.key, v)


class BoolControl(ParamControl):
    def __init__(self, p, kind, parent=None):
        super().__init__(p, kind, parent)
        self.box = QtWidgets.QCheckBox(p.label + MARK[kind])
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.box)
        self.set_value(bool(p.default))
        self.box.toggled.connect(lambda _: self._commit())

    def value(self):
        return self.box.isChecked()

    def _show(self, v):
        with QtCore.QSignalBlocker(self.box):
            self.box.setChecked(bool(v))


class ChoiceControl(ParamControl):
    def __init__(self, p, kind, parent=None):
        super().__init__(p, kind, parent)
        self.combo = QtWidgets.QComboBox()
        self.combo.addItems(list(p.choices))
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(label(p.label + MARK[kind]), 1)
        lay.addWidget(self.combo)
        self.set_value(p.default)
        self.combo.currentIndexChanged.connect(lambda _: self._commit())

    def value(self):
        return self.combo.currentText()

    def _show(self, v):
        with QtCore.QSignalBlocker(self.combo):
            self.combo.setCurrentText(str(v))


class _NumberBox(QtWidgets.QDoubleSpinBox):
    """A number box that shows 4 significant digits, so 0.000001 and 20000 both read well."""

    def textFromValue(self, v: float) -> str:
        return f"{v:.4g}"

    def valueFromText(self, text: str) -> float:
        try:
            return float(text.replace(",", "."))
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):
        try:
            float(text.replace(",", "."))
            return QtGui.QValidator.State.Acceptable, text, pos
        except ValueError:
            return QtGui.QValidator.State.Intermediate, text, pos


class NumberControl(ParamControl):
    def __init__(self, p, kind, parent=None):
        super().__init__(p, kind, parent)
        self.scale = p.display_scale
        self.integer = isinstance(p.default, int) and not isinstance(p.default, bool)
        lo = p.minimum if p.minimum is not None else 0.0
        hi = p.maximum if p.maximum is not None else max(1.0, abs(float(p.default)) * 10)
        self.lo, self.hi = lo * self.scale, hi * self.scale                   # display units
        self.log = self.lo > 0 and self.hi / self.lo >= 50                     # e.g. 10-50000 N/m, 1e-8-1e-4
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, STEPS)
        self.box = _NumberBox()
        self.box.setDecimals(12)
        self.box.setRange(self.lo, self.hi)
        self.box.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.box.setKeyboardTracking(False)
        self.box.setMinimumWidth(72)
        self.slider.setMinimumWidth(60)
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setVerticalSpacing(1)
        grid.addWidget(label(p.label + unit_text(p) + MARK[kind]), 0, 0, 1, 2)
        grid.addWidget(self.slider, 1, 0)
        grid.addWidget(self.box, 1, 1)
        self.set_value(p.default)
        self.slider.valueChanged.connect(self._slider_moved)
        self.slider.sliderReleased.connect(self._commit)
        self.box.valueChanged.connect(self._box_changed)

    # stored value <-> display value <-> slider position
    def _to_pos(self, shown: float) -> int:
        if self.hi <= self.lo:
            return 0
        if self.log:
            f = (math.log(max(shown, self.lo)) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            f = (shown - self.lo) / (self.hi - self.lo)
        return round(min(max(f, 0.0), 1.0) * STEPS)

    def _from_pos(self, pos: int) -> float:
        f = pos / STEPS
        if self.log:
            return math.exp(math.log(self.lo) + f * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + f * (self.hi - self.lo)

    def _stored(self, shown: float) -> ParamValue:
        v = shown / self.scale
        return int(round(v)) if self.integer else float(f"{v:.6g}")

    def value(self):
        return self._stored(self.box.value())

    def _show(self, v):
        shown = float(v) * self.scale
        with QtCore.QSignalBlocker(self.box), QtCore.QSignalBlocker(self.slider):
            self.box.setValue(shown)
            self.slider.setValue(self._to_pos(shown))

    def _slider_moved(self, pos: int) -> None:
        shown = self._from_pos(pos)
        if self.integer:
            shown = round(shown / self.scale) * self.scale
        with QtCore.QSignalBlocker(self.box):
            self.box.setValue(shown)
        if self.live or not self.slider.isSliderDown():   # dragging a restart setting: wait for the release
            self._commit()

    def _box_changed(self, shown: float) -> None:
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setValue(self._to_pos(shown))
        self._commit()                                   # typed (Enter or focus out): send

    def busy(self) -> bool:
        return self.slider.isSliderDown() or self.box.hasFocus()


def make_control(p: Parameter, kind: ParamKind, parent=None) -> ParamControl:
    if isinstance(p.default, bool):
        return BoolControl(p, kind, parent)
    if p.choices:
        return ChoiceControl(p, kind, parent)
    return NumberControl(p, kind, parent)
