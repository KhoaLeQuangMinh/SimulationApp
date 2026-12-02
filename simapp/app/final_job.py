"""'Compute Final': runs the current scenario at Final quality in its own process (io/runs.py: serve_run, the command
line's code), while the window keeps exploring at Interactive. One job at a time; it can be cancelled.

States (DIAGRAMS 4.2): idle -> running (preparing, reference, the scenario) -> done | failed | cancelled.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtCore

from simapp.io.runs import RunRequest, serve_run


class FinalJob(QtCore.QObject):
    phase = QtCore.Signal(str)              # what is running now
    progress = QtCore.Signal(float)         # 0..1 within the phase
    finished = QtCore.Signal(str)           # the run folder
    failed = QtCore.Signal(str)

    def __init__(self, make_simulator: Callable, runs_root: Path, parent=None):
        super().__init__(parent)
        self._make, self.runs_root = make_simulator, Path(runs_root)
        self._proc = None
        self._cancelled = False

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def start(self, request: RunRequest) -> None:
        if self.running:
            raise RuntimeError("a Final run is already running")
        ctx = mp.get_context("spawn")
        events = ctx.Queue()
        self._cancelled = False
        self._proc = ctx.Process(target=serve_run, args=(self._make, request, self.runs_root, events), daemon=True,
                                 name="simapp-final")
        self._proc.start()
        threading.Thread(target=self._read, args=(self._proc, events), daemon=True, name="simapp-final-events").start()

    def cancel(self) -> None:
        if self.running:
            self._cancelled = True
            self._proc.terminate()

    def _read(self, proc, events) -> None:
        while True:
            try:
                kind, value = events.get(timeout=0.2)
            except queue.Empty:
                if not proc.is_alive():
                    if self._cancelled:
                        self.failed.emit("cancelled")
                    else:
                        self.failed.emit(f"the Final run stopped unexpectedly (exit code {proc.exitcode})")
                    return
                continue
            except (EOFError, OSError):
                return
            if kind == "phase":
                self.phase.emit(value)
            elif kind == "progress":
                self.progress.emit(float(value))
            elif kind in ("done", "error"):
                proc.join(30)                       # report only once the process is gone: a new job can start
                (self.finished if kind == "done" else self.failed).emit(value)
                return
