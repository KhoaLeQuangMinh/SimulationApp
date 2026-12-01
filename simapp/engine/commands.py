"""Commands the window (or a script) sends to a simulation session (docs/PLAN.md, section 7.3; Command pattern).

Plain, picklable data: they cross a process boundary to the physics process. Each command knows which session
method it calls; the session decides what that means in its current state.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from simapp.domain.params import ParamValues
from simapp.domain.types import CaseRef, Quality


@dataclass(frozen=True)
class LoadCase:
    """Use this case at this quality level (prepared from the cache; the window prepares it first)."""

    ref: CaseRef
    quality: Quality
    prepare_values: ParamValues = field(default_factory=dict)

    def apply(self, session) -> None:
        session.load(self.ref, self.quality, self.prepare_values)


@dataclass(frozen=True)
class Build:
    """A new scenario: these values over the defaults (a preset). The liver returns to its CT shape."""

    values: ParamValues = field(default_factory=dict)

    def apply(self, session) -> None:
        session.build(self.values)


@dataclass(frozen=True)
class SetValues:
    """Change some settings. LIVE ones apply at the next step; a RESTART one rebuilds from the CT shape."""

    changes: ParamValues

    def apply(self, session) -> None:
        session.set_values(self.changes)


@dataclass(frozen=True)
class Run:
    def apply(self, session) -> None:
        session.run()


@dataclass(frozen=True)
class Pause:
    def apply(self, session) -> None:
        session.pause()


@dataclass(frozen=True)
class Reset:
    """Back to the CT shape with the same settings."""

    def apply(self, session) -> None:
        session.reset()


@dataclass(frozen=True)
class Shutdown:
    """Stop the session's process (handled by the process loop, not the session)."""

    def apply(self, session) -> None:
        pass
