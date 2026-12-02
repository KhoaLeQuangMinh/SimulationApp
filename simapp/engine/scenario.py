"""Run a preset, and if it has a reference, compare with the reference's result (docs/PLAN.md, section 7.4).

The reference is run on the same case and quality level, with the overrides that change the model (a stiffer
ligament applies to both runs). An override of a setting that defines the scenario (one the preset sets differently
from its reference, such as the tilt or the CO2) applies to the main run only: the reference stays what it is.

Every run's final shape is kept in a ReferenceStore under its exact settings, so a reference that was already run (as a
reference or on its own) isn't recomputed.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from simapp.domain import metrics
from simapp.domain.params import ParamValues
from simapp.engine.presets import PRESETS, Preset
from simapp.engine.simulator import RunResult, Simulator
from simapp.engine.state import SimState


class ReferenceStore(Protocol):
    def get(self, key: str) -> np.ndarray | None: ...

    def put(self, key: str, final_surface: np.ndarray) -> None: ...


class MemoryStore:
    def __init__(self):
        self._d: dict[str, np.ndarray] = {}

    def get(self, key):
        return self._d.get(key)

    def put(self, key, final_surface):
        self._d[key] = final_surface


@dataclass
class Comparison:
    reference: str
    max: float                # m, point by point
    mean: float
    p95: float
    shift: np.ndarray         # (3,) mean movement, m
    by_region: dict[str, float] = field(default_factory=dict)

    def describe(self) -> str:
        return metrics.describe_shift(self.shift)


@dataclass
class ScenarioResult:
    preset: Preset
    values: ParamValues
    result: RunResult
    state: SimState
    comparison: Comparison | None


def reference_values(defaults: ParamValues, preset: Preset, reference: Preset, overrides: ParamValues) -> ParamValues:
    """The reference's settings: its preset, plus the overrides that are not part of the scenario."""
    main, ref = {**defaults, **preset.values}, {**defaults, **reference.values}
    scenario = {k for k in main if main[k] != ref.get(k)}
    return {**ref, **{k: v for k, v in overrides.items() if k not in scenario}}


def reference_key(sim: Simulator, values: ParamValues) -> str:
    case = sim.case
    blob = json.dumps({"case": case.ref.name, "quality": case.quality.value, "nodes": len(case.liver_volume.nodes),
                       "values": {k: values[k] for k in sorted(values)}}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:20]


class ScenarioRunner:
    def __init__(self, sim: Simulator, store: ReferenceStore | None = None):
        self.sim, self.store = sim, store or MemoryStore()

    def run(self, name: str, overrides: ParamValues | None = None,
            on_record: Callable[[Simulator], None] | None = None,
            on_reference: Callable[[str, bool], None] = lambda name, cached: None,
            on_phase: Callable[[str], None] = lambda text: None) -> ScenarioResult:
        """on_record: every recorded frame (both runs); on_reference: whether the reference was stored already;
        on_phase: what is running now ("reference 'supine-check'", then the preset)."""
        preset = PRESETS[name]
        overrides = overrides or {}
        reference = None
        if preset.reference:
            ref_values = reference_values(self.sim.defaults(), preset, PRESETS[preset.reference], overrides)
            key = reference_key(self.sim, ref_values)
            reference = self.store.get(key)
            on_reference(preset.reference, reference is not None)
            if reference is None:
                on_phase(f"reference '{preset.reference}'")
                self.sim.build(ref_values)
                self.sim.run(on_record=on_record)
                reference = self.sim.state().surface_positions
                self.store.put(key, reference)
        on_phase(f"'{name}'")
        self.sim.build({**preset.values, **overrides})
        result = self.sim.run(on_record=on_record)
        state = self.sim.state()
        # Every result is stored under its exact settings, so a later preset that uses it as a reference reuses it
        self.store.put(reference_key(self.sim, self.sim.values), state.surface_positions)
        comparison = None
        if reference is not None:
            final = state.surface_positions
            d = metrics.displacement(final, reference)
            dist = np.linalg.norm(final - reference, axis=1)
            comparison = Comparison(preset.reference, d.max, d.mean, d.p95, metrics.mean_shift(final, reference),
                                    metrics.region_means(dist, self.sim.case.labels.classes,
                                                         self.sim.case.labels.names))
        return ScenarioResult(preset, dict(self.sim.values), result, state, comparison)
