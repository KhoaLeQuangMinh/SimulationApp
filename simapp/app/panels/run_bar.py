"""Run bar under the 3D view: run, pause, reset, and what the simulation is doing (status, time, speed)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from simapp.engine.session import Frame, Status

STATUS_COLOUR = {Status.RUNNING: "#2e7d32", Status.SETTLED: "#2e7d32", Status.READY: "#37474f",
                 Status.PAUSED: "#37474f", Status.STOPPED: "#8d6e00", Status.UNSTABLE: "#c62828",
                 Status.INVALID: "#c62828", Status.ERROR: "#c62828", Status.EMPTY: "#666666"}
STATUS_TEXT = {Status.SETTLED: "settled ✓", Status.READY: "ready (at the CT shape)"}


class RunBar(QtWidgets.QWidget):
    run = QtCore.Signal()
    pause = QtCore.Signal()
    reset = QtCore.Signal()
    compute_final = QtCore.Signal()
    cancel_final = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        self.run_button = QtWidgets.QPushButton("▶ Run")
        self.pause_button = QtWidgets.QPushButton("⏸ Pause")
        self.reset_button = QtWidgets.QPushButton("⟲ Reset")
        self.run_button.setToolTip("Run (Space)")
        self.pause_button.setToolTip("Pause (Space)")
        self.reset_button.setToolTip("Back to the CT shape with the same settings (R)")
        self.run_button.clicked.connect(self.run)
        self.pause_button.clicked.connect(self.pause)
        self.reset_button.clicked.connect(self.reset)
        for b in (self.run_button, self.pause_button, self.reset_button):
            lay.addWidget(b)
        self.status = QtWidgets.QLabel("starting the physics…")
        self.status.setWordWrap(True)
        self.clock = QtWidgets.QLabel("")
        self.clock.setMinimumWidth(150)
        lay.addWidget(self.status, 1)
        lay.addWidget(self.clock)
        self.final_button = QtWidgets.QPushButton("Compute Final ▸")
        self.final_button.setToolTip("Run these settings at Final quality in the background (the command line's run) "
                                     "and add the result as a snapshot; you can keep exploring meanwhile")
        self.final_button.clicked.connect(self.compute_final)
        self.final_phase = QtWidgets.QLabel()
        self.final_phase.setStyleSheet("color: #555")
        self.final_progress = QtWidgets.QProgressBar()
        self.final_progress.setRange(0, 100)
        self.final_progress.setMaximumWidth(160)
        self.final_cancel = QtWidgets.QPushButton("Cancel")
        self.final_cancel.clicked.connect(self.cancel_final)
        for w in (self.final_button, self.final_phase, self.final_progress, self.final_cancel):
            lay.addWidget(w)
        self.final_ended()
        self.last: Status = Status.EMPTY
        self.update_frame(None)

    def final_started(self) -> None:
        self.final_button.setEnabled(False)
        for w in (self.final_phase, self.final_progress, self.final_cancel):
            w.show()
        self.final_phase.setText("starting…")
        self.final_progress.setValue(0)

    def final_step(self, phase: str | None = None, fraction: float | None = None) -> None:
        if phase is not None:
            self.final_phase.setText(phase)
            self.final_progress.setValue(0)
        if fraction is not None:
            self.final_progress.setValue(int(round(fraction * 100)))

    def final_ended(self) -> None:
        self.final_button.setEnabled(True)
        for w in (self.final_phase, self.final_progress, self.final_cancel):
            w.hide()

    def update_frame(self, frame: Frame | None) -> None:
        status = frame.status if frame else Status.EMPTY
        self.last = status
        self.run_button.setEnabled(status in (Status.READY, Status.PAUSED, Status.SETTLED, Status.STOPPED))
        self.pause_button.setEnabled(status is Status.RUNNING)
        self.reset_button.setEnabled(frame is not None and status is not Status.EMPTY)
        if frame is None:
            return
        text = STATUS_TEXT.get(status, status.value)
        if frame.message and status in (Status.STOPPED, Status.UNSTABLE, Status.INVALID, Status.ERROR):
            text += f": {frame.message}"
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {STATUS_COLOUR[status]}; font-weight: 600")
        speed = f"   {frame.steps_per_second:.1f} steps/s" if status is Status.RUNNING else ""
        self.clock.setText(f"t = {frame.time:.2f} s{speed}")
