"""Scene panel: layers, the CT-shape wireframe, the cut-away, camera views and the table display mode.

Display settings only: nothing here changes the physics. It drives a Viewport through its public methods.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from simapp.app.viewport import frames
from simapp.app.viewport.layers import grouped, visible_by_default
from simapp.app.viewport.overlays import STYLE


class ScenePanel(QtWidgets.QWidget):
    def __init__(self, viewport, parent=None):
        super().__init__(parent)
        self.viewport = viewport
        self.layer_boxes: dict[str, QtWidgets.QCheckBox] = {}
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)   # grow in the scroll area, never squeeze
        self._layout.addWidget(QtWidgets.QLabel("No case loaded"))
        self._layout.addStretch(1)

    def show_case(self) -> None:
        """Rebuild the controls for the case the viewport now shows."""
        self.viewport.on_legend = lambda colouring: None       # the old legend widgets are going away
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.layer_boxes.clear()
        self._layout.addWidget(self._views())
        self._layout.addWidget(self._colour())
        self._layout.addWidget(self._cutaway())
        self._layout.addWidget(self._overlays())
        self._layout.addWidget(self._layers())
        self._layout.addWidget(self._table())
        self._layout.addStretch(1)

    # -- sections -----------------------------------------------------------------------------------------------
    def _views(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("View")
        grid = QtWidgets.QGridLayout(box)
        for i, (name, v) in enumerate(frames.VIEWS.items()):
            b = QtWidgets.QPushButton(f"{v.key}  {v.label}")
            b.setToolTip(f"Key {v.key}")
            b.clicked.connect(lambda _=False, n=name: self.viewport.set_view(n))
            grid.addWidget(b, i // 2, i % 2)
        return box

    def _colour(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Colour the liver by (key C)")
        lay = QtWidgets.QVBoxLayout(box)
        self.colour_combo = QtWidgets.QComboBox()
        for c in self.viewport.colourings:
            self.colour_combo.addItem(c.label, c.key)
        self.colour_combo.setCurrentIndex(self.viewport.colourings.index(self.viewport.colour_by))
        self.colour_combo.currentIndexChanged.connect(
            lambda i: self.viewport.set_colour_by(self.colour_combo.itemData(i)))
        self.auto_scale = QtWidgets.QCheckBox("auto scale")
        self.auto_scale.setToolTip("Fit the colour scale to the current values. Off: one fixed scale, so different "
                                   "runs can be compared.")
        self.auto_scale.toggled.connect(self.viewport.set_auto_scale)
        lay.addWidget(self.colour_combo)
        lay.addWidget(self.auto_scale)
        self.legend = QtWidgets.QWidget()
        self.legend_layout = QtWidgets.QVBoxLayout(self.legend)
        self.legend_layout.setContentsMargins(2, 4, 2, 0)
        self.legend_layout.setSpacing(2)
        lay.addWidget(self.legend)
        self.viewport.on_legend = self.show_legend
        self.show_legend(self.viewport.colouring)
        return box

    def show_legend(self, colouring) -> None:
        """List the categories of a categorical colouring (a continuous one has its colour bar in the view)."""
        while self.legend_layout.count():
            item = self.legend_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        categories = colouring.categories if colouring is not None and colouring.scalars is not None else ()
        for label, colour in categories:
            row = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            swatch = QtWidgets.QLabel()
            swatch.setFixedSize(14, 14)
            swatch.setStyleSheet(f"background: {colour}; border: 1px solid #888")
            text = QtWidgets.QLabel(label)
            text.setWordWrap(True)
            h.addWidget(swatch)
            h.addWidget(text, 1)
            self.legend_layout.addWidget(row)
        self.legend.setVisible(bool(categories))

    def cycle_colour(self) -> None:
        if hasattr(self, "colour_combo"):
            self.colour_combo.setCurrentIndex((self.colour_combo.currentIndex() + 1) % self.colour_combo.count())

    def show_colour(self, key: str) -> None:
        """Follow a colouring chosen elsewhere (e.g. "Show" in the supports panel)."""
        if hasattr(self, "colour_combo"):
            with QtCore.QSignalBlocker(self.colour_combo):
                self.colour_combo.setCurrentIndex(self.colour_combo.findData(key))

    def _overlays(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Overlays")
        lay = QtWidgets.QVBoxLayout(box)
        lay.setSpacing(2)
        self.overlay_boxes = {}
        for name, (label, on) in STYLE.items():
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(on)
            cb.toggled.connect(lambda v, n=name: self.viewport.set_overlay_visible(n, v))
            self.overlay_boxes[name] = cb
            lay.addWidget(cb)
        note = QtWidgets.QLabel("the gas appears when CO2 is on and the simulation runs")
        note.setStyleSheet("color: #666")
        note.setWordWrap(True)
        lay.addWidget(note)
        return box

    def _cutaway(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Cut-away (front of the body)")
        lay = QtWidgets.QVBoxLayout(box)
        lo, hi = self.viewport.cutaway_range()
        self.cut_enabled = QtWidgets.QCheckBox("Open the front")
        self.cut_enabled.setChecked(True)
        self.cut_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.cut_slider.setRange(0, int(round((hi - lo) * 1000)))
        self.cut_slider.setValue(int(round((min(max(0.0, lo), hi) - lo) * 1000)))
        self.cut_label = QtWidgets.QLabel()
        self.cut_slider.setToolTip("Height of the cut above the bed. The skin, abdominal wall and ribs in front of it "
                                   "are removed; the organs stay whole.")

        def update(*_):
            on = self.cut_enabled.isChecked()
            self.cut_slider.setEnabled(on)
            mm = self.cut_slider.value()
            self.cut_label.setText(f"{mm} mm above the bed" if on else "closed")
            self.viewport.set_cutaway(lo + mm / 1000 if on else None)

        self.cut_slider.valueChanged.connect(update)
        self.cut_enabled.toggled.connect(update)
        update()
        lay.addWidget(self.cut_enabled)
        lay.addWidget(self.cut_slider)
        lay.addWidget(self.cut_label)
        return box

    def _layers(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Layers")
        lay = QtWidgets.QVBoxLayout(box)
        lay.setSpacing(2)
        for group, names in grouped(self.viewport.layer_names()).items():
            title = QtWidgets.QLabel(group)
            title.setStyleSheet("font-weight: 600; margin-top: 4px")
            lay.addWidget(title)
            for name in names:
                cb = QtWidgets.QCheckBox(name)
                cb.setChecked(visible_by_default(name))
                cb.toggled.connect(lambda on, n=name: self.viewport.set_layer_visible(n, on))
                self.layer_boxes[name] = cb
                lay.addWidget(cb)
                if name == "liver":
                    ct = QtWidgets.QCheckBox("liver at its CT shape (wireframe)")
                    ct.setChecked(True)
                    ct.setStyleSheet("margin-left: 16px")
                    ct.toggled.connect(self.viewport.set_ct_shape_visible)
                    self.ct_box = ct
                    lay.addWidget(ct)
        return box

    def _table(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("When the table tilts (key T)")
        lay = QtWidgets.QVBoxLayout(box)
        self.mode_tilts = QtWidgets.QRadioButton("the table tilts in the room")
        self.mode_fixed = QtWidgets.QRadioButton("the patient stays flat")
        self.mode_tilts.setChecked(self.viewport.table_tilts)
        self.mode_fixed.setChecked(not self.viewport.table_tilts)
        self.mode_tilts.toggled.connect(self.viewport.set_table_tilts)
        lay.addWidget(self.mode_tilts)
        lay.addWidget(self.mode_fixed)
        return box

    def toggle_table_mode(self) -> None:
        if not hasattr(self, "mode_tilts"):
            return
        (self.mode_fixed if self.mode_tilts.isChecked() else self.mode_tilts).setChecked(True)
