"""Snapshots panel (docs/PLAN.md, section 10): the states kept this session. Take one (S), show it, compare two (the
difference coloured on the liver), make one the reference for the live displacement, export, rename (double-click),
delete. It only shows the list and says what was asked; the window does the work."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from simapp.io.snapshots import SnapshotStore


class SnapshotsPanel(QtWidgets.QWidget):
    take = QtCore.Signal()
    show_one = QtCore.Signal(int)
    compare = QtCore.Signal(int, int)        # colour the first by its difference from the second
    reference = QtCore.Signal(int)           # -1: back to the CT shape
    export = QtCore.Signal(int)
    training = QtCore.Signal(int)            # add to the training set (PIVOTS layout)
    delete = QtCore.Signal(int)
    renamed = QtCore.Signal(int, str)
    live = QtCore.Signal()

    def __init__(self, store: SnapshotStore, parent=None):
        super().__init__(parent)
        self.store = store
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        title = QtWidgets.QLabel("Snapshots")
        title.setStyleSheet("font-weight: 600")
        lay.addWidget(title)
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked)
        self.list.itemSelectionChanged.connect(self._selection_changed)
        self.list.itemChanged.connect(lambda item: self.renamed.emit(self.list.row(item), item.text().split("  ·")[0]))
        self.list.setMinimumHeight(70)
        self.list.setMaximumHeight(150)
        lay.addWidget(self.list)
        grid = QtWidgets.QGridLayout()
        self.buttons = {}
        for i, (key, text, tip) in enumerate((
                ("take", "Take (S)", "Keep the live state as it is now"),
                ("show", "Show", "Show the selected snapshot instead of the live liver"),
                ("compare", "Compare", "Select two: the first is coloured by how far it is from the second"),
                ("reference", "Use as reference", "Measure the live displacement from this snapshot"),
                ("export", "Export…", "Write meshes (PLY), arrays and the summary to a folder"),
                ("training", "Add to training set", "Write a training sample (PIVOTS layout): pre-op and intraop "
                 "volumes and full-resolution surfaces, the displacement, the rotations"),
                ("delete", "Delete", "Remove the selected snapshot"))):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            grid.addWidget(b, i // 3, i % 3)
            self.buttons[key] = b
        lay.addLayout(grid)
        self.buttons["take"].clicked.connect(self.take)
        self.buttons["show"].clicked.connect(lambda: self.show_one.emit(self.selected()[0]))
        self.buttons["compare"].clicked.connect(lambda: self.compare.emit(*self.selected()[:2]))
        self.buttons["reference"].clicked.connect(self._reference_clicked)
        self.buttons["export"].clicked.connect(lambda: self.export.emit(self.selected()[0]))
        self.buttons["training"].clicked.connect(lambda: self.training.emit(self.selected()[0]))
        self.buttons["delete"].clicked.connect(lambda: self.delete.emit(self.selected()[0]))
        self.live_button = QtWidgets.QPushButton("Back to the live view")
        self.live_button.clicked.connect(self.live)
        self.live_button.hide()
        lay.addWidget(self.live_button)
        self.details = QtWidgets.QLabel("Take a snapshot (S), or Compute Final under the 3D view.")
        self.details.setWordWrap(True)
        self.details.setAlignment(QtCore.Qt.AlignTop)
        self.details.setStyleSheet("color: #444")
        lay.addWidget(self.details, 1)
        self.reference_index: int | None = None
        self._selection_changed()

    def selected(self) -> list[int]:
        return sorted(self.list.row(i) for i in self.list.selectedItems())

    def refresh(self, reference_index: int | None) -> None:
        self.reference_index = reference_index
        with QtCore.QSignalBlocker(self.list):
            self.list.clear()
            for i, s in enumerate(self.store.items):
                extra = f"  ·  {s.quality.value}"
                if i == reference_index:
                    extra += "  ·  reference"
                item = QtWidgets.QListWidgetItem(s.label + extra)
                item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
                self.list.addItem(item)
        self._selection_changed()

    def set_showing(self, showing: bool) -> None:
        self.live_button.setVisible(showing)

    def _reference_clicked(self) -> None:
        i = self.selected()[0]
        self.reference.emit(-1 if i == self.reference_index else i)

    def _selection_changed(self) -> None:
        n = len(self.selected())
        for key, enabled in (("show", n == 1), ("compare", n == 2), ("reference", n == 1), ("export", n == 1),
                             ("training", n == 1), ("delete", n == 1)):
            self.buttons[key].setEnabled(enabled)
        self.buttons["reference"].setText("Stop using as reference"
                                          if n == 1 and self.selected()[0] == self.reference_index
                                          else "Use as reference")
