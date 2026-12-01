"""The window's side of the physics process (engine/session.py: serve). Starts the process, sends it commands, and
turns the Frames it publishes into a Qt signal on the window's thread.

If frames arrive faster than the window draws, only the newest is drawn; overlay changes from the skipped frames are
kept, because each frame only carries the overlays that changed.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import threading
from collections.abc import Callable
from dataclasses import replace

from PySide6 import QtCore

from simapp.engine.commands import Shutdown
from simapp.engine.session import Frame, serve


def merge(frames: list[Frame]) -> Frame:
    """The newest frame, with the overlay changes of every frame before it."""
    if len(frames) == 1:
        return frames[0]
    overlays = {}
    for f in frames:
        overlays.update(f.overlays)
    return replace(frames[-1], overlays=overlays)


class SimulationClient(QtCore.QObject):
    frame = QtCore.Signal(object)          # Frame
    stopped = QtCore.Signal(str)           # the process ended without being asked to

    def __init__(self, make_simulator: Callable, parent=None):
        super().__init__(parent)
        self._make = make_simulator         # picklable: it is called in the new process
        self._proc = None
        self._closing = False

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def start(self) -> None:
        ctx = mp.get_context("spawn")
        self._commands, self._events = ctx.Queue(), ctx.Queue()
        self._proc = ctx.Process(target=serve, args=(self._make, self._commands, self._events), daemon=True,
                                 name="simapp-physics")
        self._closing = False
        self._proc.start()
        self._reader = threading.Thread(target=self._read, args=(self._proc, self._events), daemon=True,
                                        name="simapp-frames")
        self._reader.start()

    def submit(self, command) -> None:
        if not self.alive:
            self.start()
        self._commands.put(command)

    def stop(self, timeout: float = 5.0) -> None:
        self._closing = True
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.is_alive():
            self._commands.put(Shutdown())
            proc.join(timeout)
            if proc.is_alive():
                proc.terminate()
                proc.join(2)
        self._reader.join(2)

    def _read(self, proc, events) -> None:
        while True:
            try:
                batch = [events.get(timeout=0.1)]
            except queue.Empty:
                if not proc.is_alive():
                    if not self._closing and proc is self._proc:
                        self.stopped.emit(f"The physics process stopped (exit code {proc.exitcode}).")
                    return
                continue
            except (EOFError, OSError):
                return
            while True:
                try:
                    batch.append(events.get_nowait())
                except (queue.Empty, EOFError, OSError):
                    break
            self.frame.emit(merge(batch))
