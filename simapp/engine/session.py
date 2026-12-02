"""SimulationSession: the interactive lifecycle on top of the Simulator (docs/PLAN.md, sections 7.1-7.3; state
machine in DIAGRAMS 4.1). It takes commands, steps while running, and publishes Frames: what the window draws.

No Qt and no SOFA: the window runs a session in a separate physics process (serve(), below), and tests run it
directly with a fake backend. A separate process, not a thread: SOFA holds Python's global lock while it steps (in M5
another thread got 4 % of its normal time), so a thread would freeze the window during every step. A process also
keeps the window alive if the physics crashes.
"""
from __future__ import annotations

import queue
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from simapp.domain.params import ParamKind, ParamValues
from simapp.domain.types import CaseRef, Quality
from simapp.engine.changes import kind_of_changes
from simapp.engine.commands import Shutdown
from simapp.engine.simulator import InvalidScenario, Simulator, Unstable
from simapp.engine.state import Metric, OverlaySpec


class Status(Enum):
    EMPTY = "no case"
    READY = "ready"                    # built at the CT shape, not started
    RUNNING = "running"
    PAUSED = "paused"
    SETTLED = "settled"                # stopped moving
    STOPPED = "stopped"                # reached the maximum time without settling
    UNSTABLE = "unstable"              # the physics failed; the last good shape is shown
    INVALID = "invalid"                # a validity rule fails: Run is refused until it is fixed
    ERROR = "error"


CAN_RUN = {Status.READY, Status.PAUSED, Status.SETTLED, Status.STOPPED}


@dataclass(frozen=True)
class Frame:
    """One published moment: everything the window needs to draw and report."""

    status: Status
    time: float                                        # s since the last build
    surface_positions: np.ndarray | None               # (k, 3) m; None = the CT shape (nothing built)
    metrics: dict[str, Metric] = field(default_factory=dict)
    values: ParamValues = field(default_factory=dict)  # the settings in effect
    steps_per_second: float = 0.0
    overlays: dict[str, OverlaySpec] = field(default_factory=dict)   # new or changed since the previous frame
    overlay_names: tuple[str, ...] = ()                # every overlay that should be on screen now
    diagnostics: dict[str, Any] = field(default_factory=dict)       # e.g. "dry": surface points in gas
    message: str = ""                                  # why it is invalid / unstable / stopped
    build: int = 0                                     # counts builds: a new number = back at the CT shape
    volume_positions: np.ndarray | None = None         # (n, 3) m, every tetrahedral node (for exports)


def _signature(o: OverlaySpec):
    def sig(v):
        if isinstance(v, np.ndarray):
            return (v.shape, hash(v.tobytes()))
        return v
    return o.kind, tuple(sorted((k, sig(v)) for k, v in o.data.items()))


class SimulationSession:
    def __init__(self, sim: Simulator, publish: Callable[[Frame], None], max_rate: float = 30.0,
                 clock: Callable[[], float] = time.perf_counter):
        self.sim, self.publish, self.clock = sim, publish, clock
        self.min_interval = 1.0 / max_rate
        self.status, self.message = Status.EMPTY, ""
        self.builds = 0
        self._built = False                # a scene exists that steps can run on
        self._t_change = 0.0               # simulation time of the last build or live change
        self._last_publish = -np.inf
        self._last_tick: float | None = None
        self._sps = 0.0
        self._sent: dict[str, Any] = {}    # overlay name -> signature last published

    # -- commands -------------------------------------------------------------------------------------------------
    def apply(self, command) -> None:
        """Run one command. A failing command is reported in the frame, never raised."""
        try:
            command.apply(self)
        except Exception as e:                                      # noqa: BLE001 (reported to the window)
            self._set(Status.ERROR, f"{type(e).__name__}: {e}")
            self._publish(force=True)

    def load(self, ref: CaseRef, quality: Quality, prepare_values: ParamValues) -> None:
        self.sim.load(ref, quality, prepare_values)
        self._built = False
        self._set(Status.EMPTY, f"{ref.name} loaded at {quality.value} quality")
        self._publish(force=True)

    def build(self, values: ParamValues) -> None:
        self._need_case()
        self._rebuild({**self.sim.defaults(), **values}, resume=False)

    def set_values(self, changes: ParamValues) -> None:
        self._need_case()
        kind = kind_of_changes(changes, self.sim.modules, self.sim.case)
        if kind is ParamKind.PREPARE:
            raise ValueError("preparation settings need the case to be prepared again (the window does this)")
        merged = {**(self.sim.values or self.sim.defaults()), **changes}
        if kind is ParamKind.RESTART or not self._built:
            self._rebuild(merged, resume=self.status is Status.RUNNING)
            return
        self.sim.set_values(changes)
        self._t_change = self.sim.time
        blocking = [p for p in self.sim.problems() if p.blocking]
        if blocking:
            self._set(Status.INVALID, "; ".join(p.message for p in blocking))
        elif self.status is Status.INVALID:
            self._set(Status.PAUSED)                                # fixed by this change
        elif self.status in (Status.SETTLED, Status.STOPPED):
            self._set(Status.RUNNING)                               # the balance changed: carry on
        self._publish(force=True)

    def run(self) -> None:
        if self.status in CAN_RUN:
            if self.status in (Status.SETTLED, Status.STOPPED):
                self._t_change = self.sim.time                     # another full max_time from here
            self._set(Status.RUNNING)
        self._publish(force=True)                                   # refused: the frame repeats the reason

    def pause(self) -> None:
        if self.status is Status.RUNNING:
            self._set(Status.PAUSED)
        self._publish(force=True)

    def reset(self) -> None:
        self._need_case()
        self._rebuild(self.sim.values or self.sim.defaults(), resume=False)

    # -- stepping -------------------------------------------------------------------------------------------------
    def tick(self) -> bool:
        """One simulation step if running. Returns True if it stepped."""
        if self.status is not Status.RUNNING:
            self._last_tick = None
            return False
        now = self.clock()
        if self._last_tick is not None and now > self._last_tick:
            rate = 1.0 / (now - self._last_tick)
            self._sps = rate if self._sps == 0.0 else 0.8 * self._sps + 0.2 * rate
        self._last_tick = now
        try:
            self.sim.step()
        except Unstable as e:
            self._built = False
            self._set(Status.UNSTABLE, str(e))
            self._publish(force=True)
            return True
        v = self.sim.values
        if self.sim.settled and v["solver.stop_when_settled"]:
            self._set(Status.SETTLED)
        elif self.sim.time - self._t_change >= v["solver.max_time"] - 1e-9:
            if self.sim.settled:
                self._set(Status.SETTLED)
            else:
                self._set(Status.STOPPED, f"reached the maximum time ({v['solver.max_time']:g} s) without settling")
        self._publish(force=self.status is not Status.RUNNING)
        return True

    # -- helpers --------------------------------------------------------------------------------------------------
    def _need_case(self) -> None:
        if self.sim.case is None:
            raise RuntimeError("no case loaded")

    def _rebuild(self, values: ParamValues, resume: bool) -> None:
        self._sent.clear()                                          # module state is new: send every overlay again
        try:
            self.sim.build(values)
        except InvalidScenario as e:
            self._built = False
            self.builds += 1
            self._set(Status.INVALID, str(e))
            self._publish(force=True)
            return
        self._built = True
        self.builds += 1
        self._t_change = 0.0
        self._set(Status.RUNNING if resume else Status.READY)
        self._publish(force=True)

    def _set(self, status: Status, message: str = "") -> None:
        self.status, self.message = status, message
        if status is not Status.RUNNING:
            self._sps = 0.0

    def _publish(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_publish < self.min_interval:
            return
        self._last_publish = now
        positions, metrics, diagnostics, changed, names, t, volume = None, {}, {}, {}, [], 0.0, None
        if self._built or self.status is Status.UNSTABLE:          # unstable: the last good shape
            t = self.sim.time
            state = self.sim.state()
            positions, metrics, diagnostics = state.surface_positions, state.metrics, state.diagnostics
            volume = state.volume_positions
            for o in state.overlays:
                names.append(o.name)
                sig = _signature(o)
                if self._sent.get(o.name) != sig:
                    changed[o.name], self._sent[o.name] = o, sig
            for gone in set(self._sent) - set(names):
                del self._sent[gone]
        self.publish(Frame(self.status, t, positions, metrics, dict(self.sim.values), self._sps, changed,
                           tuple(names), diagnostics, self.message, self.builds, volume))


def serve(make_simulator: Callable[[], Simulator], commands, events, max_rate: float = 30.0) -> None:
    """The physics process: run a session, taking commands from one queue and putting Frames on another, until a
    Shutdown command arrives. While running, commands are taken between steps; while idle, it waits for them."""
    session = SimulationSession(make_simulator(), events.put, max_rate)
    while True:
        try:
            command = commands.get(timeout=0.2) if session.status is not Status.RUNNING else commands.get_nowait()
        except queue.Empty:
            command = None
        while command is not None:
            if isinstance(command, Shutdown):
                return
            session.apply(command)
            try:
                command = commands.get_nowait()
            except queue.Empty:
                command = None
        session.tick()
