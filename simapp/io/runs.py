"""Run a preset and save it: the settings, versions and measurements (summary.json) and the surface frames
(frames.npz). The command line and the window's "Compute Final" both use run_preset, so their files are the same.
Runs go under runs/, which is git-ignored (patient-derived).

A run folder is self-contained: frames.npz also holds the surface triangles and what each surface point touches, so
a run can be drawn and compared without its case.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from simapp import __version__
from simapp.domain.params import ParamValues
from simapp.domain.types import CaseRef, PreparedCase, Quality
from simapp.engine.scenario import Comparison, ScenarioResult, ScenarioRunner
from simapp.engine.state import Metric

FRAME = {"units": "m", "axes": "patient frame: x toward the patient's right, y front, z head",
         "origin": "the liver's centroid; add centre_mm / 1000 for the CT's world coordinates"}


def _versions() -> dict[str, str]:
    import scipy
    out = {"simapp": __version__, "numpy": np.__version__, "scipy": scipy.__version__}
    try:
        import vtk
        out["vtk"] = vtk.vtkVersion.GetVTKVersion()
    except ImportError:
        pass
    return out


class FileReferenceStore:
    """Final shapes of reference runs, so they aren't recomputed (runs/.references/<key>.npy)."""

    def __init__(self, root: Path):
        self.root = Path(root) / ".references"

    def get(self, key: str) -> np.ndarray | None:
        f = self.root / f"{key}.npy"
        return np.load(f) if f.exists() else None

    def put(self, key: str, final_surface: np.ndarray) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        np.save(self.root / f"{key}.npy", final_surface)


def summary_of(case: PreparedCase, preset: str, description: str, values: ParamValues, time_s: float, settled: bool,
               metrics: dict[str, Metric], source: str, wall_time: float | None = None,
               comparison: Comparison | None = None) -> dict:
    """The summary every saved state carries (summary.json): what was simulated, how, and what came out, plus where
    each part of the case came from (measured, transferred, default, drawn by the user)."""
    out = {"preset": preset, "description": description, "case": case.ref.name, "quality": case.quality.value,
           "source": source, "values": values, "time": time_s, "settled": settled,
           "metrics": {k: {"value": m.value, "unit": m.unit, "label": m.label} for k, m in metrics.items()},
           "frame": {**FRAME, "centre_mm": np.asarray(case.centre).tolist()},
           "provenance": {"case": {k: p.value for k, p in case.provenance.items()},
                          "support_regions": {r.name: r.provenance.value for r in case.support_regions.regions}},
           "versions": _versions()}
    if wall_time is not None:
        out["wall_time_s"] = round(wall_time, 1)
    if comparison is not None:
        c = comparison
        out["vs_reference"] = {"reference": c.reference, "max_m": c.max, "mean_m": c.mean, "p95_m": c.p95,
                               "shift_m": c.shift.tolist(), "shift": c.describe(), "by_region_m": c.by_region}
    return out


def save_run(root: Path, case: PreparedCase, run: ScenarioResult, wall_time: float) -> Path:
    name = run.preset.name
    folder = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}_{case.ref.name}_{case.quality.value}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    r, state = run.result, run.state
    np.savez_compressed(folder / "frames.npz", times=np.array(r.times), frames=np.array(r.frames),
                        max_displacement=np.array(r.max_displacement), rest=r.frames[0],
                        triangles=case.liver_surface.triangles, classes=case.labels.classes,
                        class_names=np.array(case.labels.names), nodes_rest=case.liver_volume.nodes,
                        nodes_final=state.volume_positions, tetrahedra=case.liver_volume.tetrahedra)
    summary = summary_of(case, name, run.preset.description, run.values, state.time, r.settled, state.metrics,
                         "command line run", wall_time, run.comparison)
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return folder


def load_run(folder: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """A saved run: its summary and its arrays."""
    folder = Path(folder)
    with np.load(folder / "frames.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return json.loads((folder / "summary.json").read_text()), arrays


@dataclass(frozen=True)
class RunRequest:
    """One preset run, as the command line takes it: a preset plus changed settings."""

    case_dir: Path
    quality: Quality
    preset: str
    overrides: ParamValues = field(default_factory=dict)
    prepare_values: ParamValues = field(default_factory=dict)


def run_preset(sim, request: RunRequest, out: Path, on_record: Callable | None = None,
               on_reference: Callable[[str, bool], None] = lambda name, cached: None,
               on_phase: Callable[[str], None] = lambda text: None,
               progress: Callable[[str, float], None] = lambda step, f: None) -> tuple[Path, ScenarioResult]:
    """Load the case, run the preset (its reference first, if it has one and it isn't stored yet) and save the run."""
    case_dir = Path(request.case_dir).resolve()
    sim.load(CaseRef(case_dir.name, case_dir), request.quality, request.prepare_values, progress)
    t0 = time.time()
    run = ScenarioRunner(sim, FileReferenceStore(out)).run(request.preset, request.overrides, on_record, on_reference,
                                                           on_phase)
    return save_run(out, sim.case, run, time.time() - t0), run


def serve_run(make_simulator: Callable, request: RunRequest, out: Path, events) -> None:
    """A run in its own process (the window's "Compute Final"): progress and the result go on `events` as
    ("phase", text), ("progress", 0..1), ("done", folder) or ("error", message)."""
    try:
        sim = make_simulator()
        events.put(("phase", f"preparing the case ({request.quality.value})"))
        folder, _ = run_preset(
            sim, request, out,
            on_record=lambda s: events.put(("progress", min(1.0, s.time / max(s.values["solver.max_time"], 1e-9)))),
            on_phase=lambda text: events.put(("phase", f"running {text}")),
            progress=lambda step, f: events.put(("progress", f)))
        events.put(("done", str(folder)))
    except Exception as e:                                          # noqa: BLE001 (reported to the window)
        events.put(("error", f"{type(e).__name__}: {e}"))
