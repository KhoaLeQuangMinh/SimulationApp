"""Prepares a case in a background thread, so the window stays responsive while a new case is prepared (minutes)
or loaded from the cache (seconds). Talks to the CaseProvider port only."""
from __future__ import annotations

import traceback

from PySide6 import QtCore

from simapp.domain.params import ParamValues
from simapp.domain.types import CaseRef, Quality
from simapp.ports.case_provider import CaseProvider

STACK_BYTES = 64 * 1024 * 1024


class CaseLoader(QtCore.QThread):
    progress = QtCore.Signal(str, float)        # step name, fraction 0..1
    loaded = QtCore.Signal(object)              # PreparedCase
    failed = QtCore.Signal(str)

    def __init__(self, provider: CaseProvider, ref: CaseRef, quality: Quality, parent=None,
                 values: ParamValues | None = None):
        super().__init__(parent)
        self.provider, self.ref, self.quality, self.values = provider, ref, quality, values or {}
        # macOS gives a QThread 512 KB of stack; OpenBLAS (numpy.linalg) overflows it during preparation
        self.setStackSize(STACK_BYTES)

    def run(self) -> None:
        try:
            case = self.provider.prepare(self.ref, self.quality, self.values,
                                         lambda step, f: self.progress.emit(step, f))
        except Exception as e:                  # a failed preparation is shown, never a crash
            self.failed.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        else:
            self.loaded.emit(case)
