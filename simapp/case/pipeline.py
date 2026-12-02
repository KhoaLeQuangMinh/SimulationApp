"""Runs preparation steps in dependency order, re-running only those whose cache key changed.

A step whose output is cached is loaded without loading its inputs, so a fully cached case never opens the CT.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from simapp.case.cache import Cache, make_key
from simapp.case.loader import CaseVolume
from simapp.case.steps import PrepStep, StepContext
from simapp.domain.params import ParamValues
from simapp.domain.types import Quality

STEP_CODE_VERSION = "m1"      # bump to invalidate every cached step after a change in shared preparation code


class Pipeline:
    def __init__(self, steps: tuple[PrepStep, ...], cache: Cache):
        self.steps = {s.name: s for s in steps}
        self.cache = cache

    def parameter_defaults(self) -> ParamValues:
        return {p.key: p.default for s in self.steps.values() for p in s.parameters()}

    def keys(self, fingerprint: str, quality: Quality, values: ParamValues) -> dict[str, str]:
        keys: dict[str, str] = {}

        def key(name: str) -> str:
            if name not in keys:
                s = self.steps[name]
                keys[name] = make_key(case=fingerprint, step=name, version=f"{STEP_CODE_VERSION}.{s.version}",
                                      quality=quality.value if s.per_quality else None,
                                      params={**{p.key: values[p.key] for p in s.parameters()},
                                              **{k: values[k] for k in getattr(s, "uses", ())}},
                                      inputs={r: key(r) for r in s.requires})
            return keys[name]

        for n in self.steps:
            key(n)
        return keys

    def is_cached(self, case: str, keys: dict[str, str], targets: list[str]) -> bool:
        return all(self.cache.has(case, t, keys[t]) for t in targets)

    def run(self, case: str, open_volume: Callable[[], CaseVolume], keys: dict[str, str], quality: Quality,
            values: ParamValues, targets: list[str],
            progress: Callable[[str, float], None] = lambda s, f: None) -> dict[str, Any]:
        volume: list[CaseVolume] = []

        def vol() -> CaseVolume:
            if not volume:
                progress("load CT", 0.0)
                volume.append(open_volume())
            return volume[0]

        to_run = self._missing(case, keys, targets)
        done: dict[str, Any] = {}

        def get(name: str) -> Any:
            if name in done:
                return done[name]
            if self.cache.has(case, name, keys[name]):
                done[name] = self.cache.load(case, name, keys[name])
                return done[name]
            step = self.steps[name]
            inputs = {r: get(r) for r in step.requires}
            progress(name, len([n for n in to_run if n in done]) / max(len(to_run), 1))
            out = step.run(StepContext(vol, quality, values, inputs))
            self.cache.store(case, name, keys[name], out)
            done[name] = out
            return out

        result = {t: get(t) for t in targets}
        progress("done", 1.0)
        return result

    def _missing(self, case: str, keys: dict[str, str], targets: list[str]) -> list[str]:
        """Steps that will actually run (not cached, and needed by an uncached target)."""
        out: list[str] = []

        def visit(name: str):
            if name in out or self.cache.has(case, name, keys[name]):
                return
            for r in self.steps[name].requires:
                visit(r)
            out.append(name)

        for t in targets:
            visit(t)
        return out
