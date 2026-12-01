"""Save a simulation run: the settings, versions and measurements (summary.json) and the surface frames (frames.npz).
Runs go under runs/, which is git-ignored (patient-derived)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from simapp import __version__
from simapp.domain.types import PreparedCase
from simapp.engine.scenario import ScenarioResult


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


def save_run(root: Path, case: PreparedCase, run: ScenarioResult, wall_time: float) -> Path:
    name = run.preset.name
    folder = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}_{case.ref.name}_{case.quality.value}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    r, state = run.result, run.state
    np.savez_compressed(folder / "frames.npz", times=np.array(r.times), frames=np.array(r.frames),
                        max_displacement=np.array(r.max_displacement), rest=r.frames[0])
    summary = {"preset": name, "description": run.preset.description, "case": case.ref.name,
               "quality": case.quality.value, "values": run.values, "time": state.time, "settled": r.settled,
               "wall_time_s": round(wall_time, 1),
               "metrics": {k: {"value": m.value, "unit": m.unit, "label": m.label} for k, m in state.metrics.items()},
               "versions": _versions()}
    if run.comparison:
        c = run.comparison
        summary["vs_reference"] = {"reference": c.reference, "max_m": c.max, "mean_m": c.mean, "p95_m": c.p95,
                                   "shift_m": c.shift.tolist(), "shift": c.describe(), "by_region_m": c.by_region}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return folder
