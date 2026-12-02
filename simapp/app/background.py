"""Run one function off the window's thread (exports that build meshes or write large files), with the bigger stack
numpy and VTK need on macOS, and report the result or the error."""
from __future__ import annotations

import traceback
from collections.abc import Callable

from PySide6 import QtCore

from simapp.app.case_loader import STACK_BYTES


class BackgroundTask(QtCore.QThread):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, work: Callable[[], object], parent=None):
        super().__init__(parent)
        self.work = work
        self.setStackSize(STACK_BYTES)

    def run(self) -> None:
        try:
            result = self.work()
        except Exception as e:                  # reported, never a crash
            self.failed.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        else:
            self.done.emit(result)
