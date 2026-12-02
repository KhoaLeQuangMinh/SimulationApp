"""A stand-in for SimulationClient: the real session, in this process, on the fake backend. Tests step it."""
from __future__ import annotations

from PySide6 import QtCore

from simapp.engine.modules.registry import default_modules
from simapp.engine.session import SimulationSession
from simapp.engine.simulator import Simulator
from tests.engine.fakes import FakeBackend, FixedCases


class InProcessClient(QtCore.QObject):
    frame = QtCore.Signal(object)
    stopped = QtCore.Signal(str)

    def __init__(self, case):
        super().__init__()
        self.session = SimulationSession(Simulator(FakeBackend(), FixedCases(case), default_modules()),
                                         self.frame.emit, max_rate=1e9)
        self.commands = []
        self.alive = True

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def submit(self, command) -> None:
        self.commands.append(command)
        self.session.apply(command)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.session.tick()


class FakeFinalJob(QtCore.QObject):
    """A stand-in for FinalJob: records the request; the test decides when it finishes."""

    phase = QtCore.Signal(str)
    progress = QtCore.Signal(float)
    finished = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.requests = []
        self.running = False

    def start(self, request) -> None:
        self.requests.append(request)
        self.running = True

    def cancel(self) -> None:
        if self.running:
            self.running = False
            self.failed.emit("cancelled")
