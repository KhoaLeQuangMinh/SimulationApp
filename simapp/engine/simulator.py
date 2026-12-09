"""The Simulator: builds a scene from the modules, steps it, and measures it. It knows only the two ports
(CaseProvider, PhysicsBackend) and the module interfaces: never SOFA, never case files (docs/PLAN.md, section 7).

M2 provides the synchronous core used by the command line. The worker thread and command queue for the window are
added in M5 on top of these methods.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from simapp.domain import metrics
from simapp.domain.gravity import ramp
from simapp.domain.params import Parameter, ParamValues
from simapp.domain.support import SupportKind
from simapp.domain.types import CaseRef, PreparedCase, Quality
from simapp.engine import validity
from simapp.engine.modules.base import MetricProvider, OverlayProvider, SceneContributor, StepContext, StepHook
from simapp.engine.modules.support import enabled_regions
from simapp.engine.settle import SettleDetector
from simapp.engine.state import Metric, SimState
from simapp.ports.backend import PhysicsBackend, SceneSpec
from simapp.ports.case_provider import CaseProvider, Progress


def implausible(positions: np.ndarray, rest: np.ndarray, max_speed: float, max_displacement: float,
                speed_limit: float) -> str | None:
    """Why a state can't be physical, or None. Non-finite numbers, a node farther from its CT position than
    max_displacement (bigger than the abdomen), or faster than speed_limit."""
    if not np.isfinite(positions).all():
        return "non-finite positions"
    d = float(np.linalg.norm(positions - rest, axis=1).max())
    if d > max_displacement:
        return f"a point moved {d * 1000:.0f} mm from its CT position (limit {max_displacement * 1000:.0f} mm)"
    if not np.isfinite(max_speed) or max_speed > speed_limit:
        return f"a point moved at {max_speed:.2f} m/s (limit {speed_limit:.2f} m/s)"
    return None


class InvalidScenario(RuntimeError):
    def __init__(self, problems: list[validity.Problem]):
        super().__init__("; ".join(p.message for p in problems))
        self.problems = problems


class Unstable(RuntimeError):
    """The simulation produced non-finite or implausible positions; the last good state is kept.

    Finite is not enough: a solver blow-up can stay finite for a while (a liver "moving" 1.2 km), so positions are also
    checked against plausible limits (solver.max_displacement, solver.max_speed)."""


@dataclass
class RunResult:
    times: list[float] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)       # surface positions, m
    max_displacement: list[float] = field(default_factory=list)  # m, surface
    settled: bool = False
    stopped_at: float = 0.0


class Simulator:
    def __init__(self, backend: PhysicsBackend, cases: CaseProvider, modules: list,
                 rules: tuple[validity.Rule, ...] = validity.DEFAULT_RULES):
        self.backend, self.cases, self.modules, self.rules = backend, cases, modules, rules
        self.case: PreparedCase | None = None
        self.values: ParamValues = {}
        self.time = 0.0
        self.max_speed = 0.0
        self.settled = False

    # -- parameters ---------------------------------------------------------------------------------------------------
    def parameters(self) -> list[Parameter]:
        return [p for m in self.modules if hasattr(m, "parameters") for p in m.parameters()]

    def defaults(self) -> ParamValues:
        return {p.key: p.default for p in self.parameters()}

    # -- lifecycle ----------------------------------------------------------------------------------------------------
    def load(self, ref: CaseRef, quality: Quality, prepare_values: ParamValues | None = None,
             progress: Progress = lambda s, f: None) -> PreparedCase:
        self.case = self.cases.prepare(ref, quality, prepare_values or {}, progress)
        return self.case

    def problems(self, values: ParamValues | None = None) -> list[validity.Problem]:
        return validity.check(self.case, {**self.defaults(), **(values or self.values)}, self.modules, self.rules)

    def build(self, values: ParamValues | None = None) -> None:
        """Build the scene at the CT shape. Raises InvalidScenario if a blocking validity rule fails."""
        if self.case is None:
            raise RuntimeError("load a case first")
        self.values = {**self.defaults(), **(values or {})}
        blocking = [p for p in self.problems(self.values) if p.blocking]
        if blocking:
            raise InvalidScenario(blocking)
        scene = SceneSpec()
        for m in self.modules:
            if isinstance(m, SceneContributor):
                m.contribute(scene, self.case, self.values)
        self.backend.build(scene)
        self.rest = self.backend.positions()
        self.rest_surface = self.backend.surface_positions()
        self._last_good = self.rest.copy()
        self._last_good_surface = self.rest_surface.copy()
        self.time, self.max_speed, self.settled, self.unstable = 0.0, 0.0, False, False
        self._settle = SettleDetector(self.values["solver.settle_speed"], self.values["solver.settle_hold"],
                                      self.values["solver.ramp_time"],
                                      window_steps=int(self.values["solver.settle_window_steps"]),
                                      tol=float(self.values["solver.settle_tol"]))
        self._shared: dict = {}

    def set_values(self, changes: ParamValues) -> None:
        """Apply LIVE changes; they take effect at the next step. (RESTART changes: call build() again.)"""
        self.values = {**self.values, **changes}

    # -- stepping -----------------------------------------------------------------------------------------------------
    def step(self) -> None:
        dt = self.values["solver.dt"]
        t = self.time + dt
        ctx = StepContext(time=t, dt=dt, ramp=ramp(t, self.values["solver.ramp_time"]),
                          positions=self.backend.positions(), surface_positions=self.backend.surface_positions(),
                          rest_positions=self.rest, case=self.case, values=self.values, backend=self.backend)
        for m in self.modules:
            if isinstance(m, StepHook):
                m.before_step(ctx)
        self.backend.step(dt)
        x = self.backend.positions()
        speed = float(np.linalg.norm(self.backend.velocities(), axis=1).max())
        problem = implausible(x, self.rest, speed, self.values["solver.max_displacement"],
                              self.values["solver.max_speed"])
        if problem:
            self.unstable = True
            raise Unstable(f"the simulation became unstable at t = {t:.2f} s: {problem}")
        self._last_good = x
        self._last_good_surface = self.backend.surface_positions()
        self._shared = ctx.shared
        self.time = t
        self.max_speed = speed
        self.settled = self._settle.update(t, self.max_speed, surface=self._last_good_surface)

    def run(self, max_time: float | None = None, record_every: float = 0.1,
            on_record: Callable[[Simulator], None] | None = None) -> RunResult:
        """Step until max_time (default: solver.max_time), or until settled if solver.stop_when_settled."""
        end = self.values["solver.max_time"] if max_time is None else max_time
        out = RunResult()
        next_record = 0.0
        self._record(out)
        while self.time < end - 1e-9:
            self.step()
            if self.time >= next_record + record_every - 1e-9 or self.time >= end - 1e-9:
                next_record = self.time
                self._record(out)
                if on_record:
                    on_record(self)
            if self.settled and self.values["solver.stop_when_settled"]:
                break
        out.settled, out.stopped_at = self.settled, self.time
        return out

    def _record(self, out: RunResult) -> None:
        s = self._last_good_surface
        out.times.append(self.time)
        out.frames.append(s)
        out.max_displacement.append(float(np.linalg.norm(s - self.rest_surface, axis=1).max()))

    # -- measuring ----------------------------------------------------------------------------------------------------
    def soft_vertices(self) -> np.ndarray:
        """Surface vertices that belong to enabled soft-contact regions (allowed to press into a neighbour)."""
        mask = np.zeros(len(self.rest_surface), bool)
        soft = [r for r in enabled_regions(self.case, self.values) if r.kind is SupportKind.SOFT_CONTACT]
        if soft:
            from scipy.spatial import cKDTree
            tree = cKDTree(self.case.liver_surface.vertices)
            for r in soft:
                mask[tree.query(r.patch.points)[1]] = True
        return mask

    def state(self) -> SimState:
        s = self._last_good_surface                 # after an instability, the last good shape
        d = metrics.displacement(s, self.rest_surface)
        m = {"max_displacement": Metric(d.max, "m", "Max displacement"),
             "mean_displacement": Metric(d.mean, "m", "Mean displacement"),
             "p95_displacement": Metric(d.p95, "m", "95th percentile displacement"),
             "max_speed": Metric(self.max_speed, "m/s", "Max speed")}
        if self.case.leak_map is not None:
            m["rigid_leak"] = Metric(metrics.leak_fraction(s, self.case.leak_map, self.soft_vertices()), "",
                                     "Surface inside a rigid neighbour (> 3 mm)")
        overlays = []
        for mod in self.modules:
            if isinstance(mod, MetricProvider):
                m.update(mod.metrics(None, self.case, self.values))
            if isinstance(mod, OverlayProvider):
                overlays += mod.overlays(None, self.case, self.values)
        return SimState(self.time, s, self.max_speed, self.settled, m, tuple(overlays), dict(self._shared),
                        self._last_good.copy())
